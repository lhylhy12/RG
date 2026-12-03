"""开发/封存评测入口；旧评测、训练与FRM诊断代码保持不变。"""
import argparse
import csv
import io
import os
import sys
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import torch

from rgbt.common import canonical, digest, manifest, read_json, sha256, write_json
from rgbt.data import load_pair, verify_files
from rgbt.model import build_model, load_segmentation
from rgbt.b3_modules import ARMS, attach_variant, gate_architecture_from_run
from rgbt.robustness import all_scores, condition_list, confusion, corrupt as legacy_corrupt, sample_seed
from rgbt.runtime import code_identity, model_state_sha
from eval_robust import predict_logits


def load_protocol(path):
    path = Path(path)
    checksum = path.parent/'stress_protocols_v1.sha256'
    registered = {line.split()[1]:line.split()[0] for line in checksum.read_text(encoding='ascii').splitlines()}
    if registered.get(path.name) != sha256(path):
        raise ValueError('协议文件与注册SHA256不匹配；不要覆盖v1来调整考卷')
    p = read_json(path)
    if p['phase'] == 'development':
        ref = p['rng_reference']
        old_path = path.parent/ref['file']
        old = read_json(old_path)
        if sha256(old_path)!=ref['file_sha256'] or digest(old)!=ref['payload_sha256']:
            raise ValueError('旧robust_v1引用已改变')
        if sha256(ROOT/'rgbt/robustness.py')!=ref['implementation_sha256']:
            raise ValueError('旧退化实现已改变，无法保证原18项逐像素一致')
        for field in ('seed','mean','std','conditions','severity_levels'):
            value=p['condition_specs'] if field=='conditions' else p[field]
            if value!=old[field]:raise ValueError(f'开发协议改变了旧考卷字段: {field}')
        cases = condition_list(old)
    elif p['phase'] == 'sealed':
        old = None
        cases = [(name,s) for name,c in p['condition_specs'].items() for s in c['levels']]
    else:
        raise ValueError('未知协议阶段')
    if len(cases)!=p['condition_count']:raise ValueError('条件数量不符')
    return p,old,cases


def definition(p, name):
    if p['phase']=='sealed':return p['condition_specs'][name]
    role = 'reference' if name=='clean' else ('development_missing' if name in ('rgb_only','thermal_only') else 'development_stress')
    return dict(role=role,family=name)


def rect_mask(h,w,fraction,aspect_range,rng):
    area = h*w*fraction
    low = max(aspect_range[0],area/(h*h))
    high = min(aspect_range[1],w*w/area)
    aspect = float(np.exp(rng.uniform(np.log(low),np.log(high))))
    bh = min(h,max(1,round(np.sqrt(area/aspect))))
    bw = min(w,max(1,round(np.sqrt(area*aspect))))
    y,x = int(rng.integers(0,h-bh+1)),int(rng.integers(0,w-bw+1))
    mask = np.zeros((h,w),bool); mask[y:y+bh,x:x+bw]=True
    return mask


def normalized_unit(a,p):
    return np.ascontiguousarray(((np.clip(a,0,1).astype(np.float32)-np.array(p['mean'],np.float32))/np.array(p['std'],np.float32)).transpose(2,0,1))


def make_inputs(rgb,thermal,p,old,dataset,item,name,severity):
    """GT-independent. Returns two normalized tensors plus optional fault-region mask."""
    h,w = rgb.shape[:2]
    if p['phase']=='development':
        a,b = legacy_corrupt(rgb,thermal,old,dataset,item,name,severity)
        mask = None
        if name in ('glare','patch_drop'):
            rng = np.random.default_rng(sample_seed(old,dataset,item,name,severity))
            params = old['conditions'][name]; level=severity-1
            if name=='glare':
                cy,cx = rng.uniform(0,h),rng.uniform(0,w)
                yy,xx = np.ogrid[:h,:w]
                radius = min(h,w)*params['radius_fraction'][level]
                alpha = np.exp(-((yy-cy)**2+(xx-cx)**2)/(2*radius**2))*params['strength'][level]
                mask = alpha>=p['local_spatial_fault_slices']['glare']['alpha_threshold']
            else:
                # Reproduce original draw order and rounding exactly, not the new rect helper.
                area = h*w*params['area_fraction'][level]; aspect=float(rng.uniform(.5,2))
                bh,bw = min(h,max(1,round(np.sqrt(area/aspect)))),min(w,max(1,round(np.sqrt(area*aspect))))
                y,x = int(rng.integers(0,h-bh+1)),int(rng.integers(0,w-bw+1))
                mask = np.zeros((h,w),bool);mask[y:y+bh,x:x+bw]=True
        return a,b,mask
    params=p['condition_specs'][name]
    if severity not in params['levels']:raise ValueError('未注册的严重度')
    seed_item=f'fixed_sensor_width_{w}' if name=='thermal_fpn' else item
    rng=np.random.default_rng(sample_seed(p,dataset,seed_item,name,severity))
    a=np.asarray(rgb,np.float32)/255
    b=np.asarray(thermal,np.float32)/255
    if b.ndim==2:b=np.repeat(b[...,None],3,axis=2)
    if a.shape!=b.shape or a.shape[2]!=3:raise ValueError('两路尺寸/通道不符')
    a,b=a.copy(),b.copy(); level=severity-1; mask=None
    if name=='rain_streak':
        layer=Image.new('L',(w,h),0);draw=ImageDraw.Draw(layer)
        count=max(1,round(h*w*params['density'][level]))
        length=min(h,w)*params['length_min_dim_fraction'][level]
        angle=np.deg2rad(rng.uniform(*params['angle_degrees']))
        for x,y in rng.uniform([0,0],[w,h],size=(count,2)):
            draw.line((x,y,x+length*np.sin(angle),y+length*np.cos(angle)),fill=255,width=params['width_px'][level])
        layer=layer.filter(ImageFilter.GaussianBlur(params['blur_radius_px']))
        alpha=np.asarray(layer,dtype=np.float32)[...,None]/255*params['opacity'][level]
        a=a*(1-alpha)+alpha
    elif name=='jpeg':
        stream=io.BytesIO()
        Image.fromarray(np.asarray(rgb,dtype=np.uint8)).save(stream,format='JPEG',quality=params['quality'][level],
            subsampling=params['subsampling'],optimize=params['optimize'],progressive=params['progressive'])
        stream.seek(0)
        with Image.open(stream) as im:a=np.asarray(im.convert('RGB'),np.float32)/255
    elif name=='thermal_contrast':
        center=b.mean((0,1),keepdims=True,dtype=np.float64).astype(np.float32)
        b=center+params['gain'][level]*(b-center)
    elif name=='thermal_local_inversion':
        mask=rect_mask(h,w,params['area_fraction'][level],params['aspect_ratio'],rng)
        strength=params['strength'][level]
        b[mask]=(1-strength)*b[mask]+strength*(1-b[mask])
    elif name=='thermal_fpn':
        b=b+rng.normal(0,params['column_bias_sigma'][level],(1,w,1))
    elif name=='rgb_occlusion':
        mask=rect_mask(h,w,params['area_fraction'][level],params['aspect_ratio'],rng)
        a[mask]=params['raw_fill']
    elif name=='thermal_misalignment':
        direction=params['directions'][int(rng.integers(0,len(params['directions'])))];shift=params['shift_px'][level]
        dx=shift if direction=='right' else (-shift if direction=='left' else 0)
        dy=shift if direction=='down' else (-shift if direction=='up' else 0)
        yy=np.clip(np.arange(h)-dy,0,h-1);xx=np.clip(np.arange(w)-dx,0,w-1)
        b=b[yy[:,None],xx[None,:]]
    elif name=='thermal_raw_black':b.fill(0)
    elif name=='rgb_raw_black':a.fill(0)
    elif name!='clean':raise ValueError(f'无对应实现: {name}')
    a,b=normalized_unit(a,p),normalized_unit(b,p)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):raise ValueError('退化产生非有限输入')
    return a,b,mask


def names_for_split(meta,split,split_file):
    if split in ('train_sub','val_sub'):
        if not split_file:raise ValueError('FMB val_sub必须显式传--split-file')
        plan=read_json(split_file);payload=dict(plan);saved=payload.pop('payload_sha256')
        if digest(payload)!=saved or plan['source']['manifest_sha256']!=meta['manifest_sha256']:
            raise ValueError('FMB划分清单身份不匹配')
        a,b=set(plan['splits']['train_sub']),set(plan['splits']['val_sub'])
        if a&b or a|b!=set(meta['splits']['train']) or (a|b)&set(meta['splits']['test']):
            raise ValueError('FMB子集不是原train的完整不交划分')
        return plan['splits'][split]
    return meta['splits'][split]


def immutable_json(path,value):
    if path.exists():
        if read_json(path)!=value:raise ValueError(f'已冻结内容不同，拒绝覆盖: {path}')
    else:write_json(path,value)


def freeze(args):
    p,_,_=load_protocol(args.protocol)
    if p['phase']!='sealed':raise ValueError('freeze仅适用于封存协议')
    if not args.confirm_no_heldout_exposure:
        raise ValueError('先核对训练/开发从未使用5个保留家族，再显式声明--confirm-no-heldout-exposure')
    meta=manifest(args.data);roster=[]
    for value in args.checkpoints:
        run_id,path=value.split('=',1)
        if not run_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in run_id):
            raise ValueError('run ID只允许字母、数字、下划线和横线')
        roster.append(dict(run_id=run_id,checkpoint_sha256=sha256(path)))
    if len({r['run_id'] for r in roster})!=len(roster):raise ValueError('重复run ID')
    record=dict(protocol='rgbt_sealed_campaign_freeze_v1',stress_protocol_sha256=digest(p),
        dataset=meta['dataset'],manifest_sha256=meta['manifest_sha256'],split='test',
        campaign_output=str(Path(args.campaign_output).resolve()),
        method_spec_sha256=sha256(args.method_spec),
        heldout_families_not_used_in_train_or_dev=True,
        heldout_family_audit_is_user_declaration_not_automatic_proof=True,
        reserved_families=sorted({c['family'] for c in p['condition_specs'].values() if c['role']=='unseen_candidate'}),
        generator_sha256=sha256(__file__),legacy_code_sha256=code_identity(),runs=roster,
        inference=dict(precision='fp32',scales=[1.0],horizontal_flip=False))
    record['payload_sha256']=digest(record)
    immutable_json(Path(args.output),record)
    print('FROZEN: 仅登记权重/方案/协议哈希；未读取评测图像或运行模型。')


@torch.inference_mode()
def evaluate_case(model,root,meta,names,p,old,name,severity,device):
    n=len(meta['class_names']);groups={'overall':np.zeros((n,n),np.int64)}
    if p['phase']=='sealed' and meta['dataset']=='mfnet':
        groups.update(day=np.zeros((n,n),np.int64),night=np.zeros((n,n),np.int64))
    day=set(meta['splits'].get('test_day',[]));per_image=[]
    for index,item in enumerate(names):
        rgb,thermal,gt=load_pair(root,item)
        a,b,mask=make_inputs(rgb,thermal,p,old,meta['dataset'],item,name,severity)
        logits=predict_logits(model,torch.from_numpy(a[None]).to(device),torch.from_numpy(b[None]).to(device))
        pred=logits.argmax(1)[0].cpu().numpy();hist=confusion(gt,pred,n);groups['overall']+=hist
        if 'day' in groups:groups['day' if item in day else 'night']+=hist
        row=dict(sample_id=item,confusion_matrix=hist.tolist())
        if mask is not None:
            local={}
            for label,keep in (('fault_region',mask),('outside_fault_region',~mask)):
                masked=gt.astype(np.int64,copy=True);masked[~keep]=255
                part=confusion(masked,pred,n);groups.setdefault(label,np.zeros((n,n),np.int64));groups[label]+=part
                local[label]=part.tolist()
            row['local_region_confusion_matrices']=local
        per_image.append(row)
        if (index+1)%50==0:print(f'[{name}/{severity}] {index+1}/{len(names)}',flush=True)
    return dict(condition=name,severity=severity,**definition(p,name),sample_count=len(names),
        groups={key:all_scores(hist,meta['dataset']) for key,hist in groups.items()},per_image=per_image)


def output_tables(out,reports,identity,meta,p):
    rows=[]
    for r in reports:
        for group,scopes in r['groups'].items():
            for scope,s in scopes.items():
                rows.append(dict(condition=r['condition'],severity=r['severity'],role=r['role'],family=r['family'],
                    group=group,scope=scope,mIoU_percent=100*s['mIoU'],
                    evaluated_pixels=s['evaluated_pixels'],
                    **{f'IoU_{i}_{meta["class_names"][i]}_percent':100*v for i,v in enumerate(s['IoU_per_class'])}))
    with (out/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    aggregates={}
    for scope in reports[0]['groups']['overall']:
        values={}
        roles=sorted({r['role'] for r in reports if r['role']!='reference'})
        for role in roles:
            families={}
            for r in reports:
                if r['role']==role:families.setdefault(r['family'],[]).append(r['groups']['overall'][scope]['mIoU'])
            values[role+'_family_mean']=float(np.mean([np.mean(v) for v in families.values()]))
        clean=next(r for r in reports if r['condition']=='clean')
        values['clean_reference']=clean['groups']['overall'][scope]['mIoU']
        if p['phase']=='development':
            missing=values['development_missing_family_mean']
            values['Avg-Missing_including_clean']=(2*missing+values['clean_reference'])/3
        aggregates[scope]=values
    write_json(out/'source_report.json',dict(identity=identity,aggregates=aggregates,conditions=reports,class_names=meta['class_names']))
    note='开发18项与原robust_v1逐像素同考卷；局部切片不进入overall均值。' if p['phase']=='development' else '封存评测：候选未见家族、已知家族迁移、raw-black编码对照分别汇总；曝光审计声明已冻结。'
    text=[f'数据集：{meta["dataset"]}；划分：{identity["split"]}；样本：{reports[0]["sample_count"]}',
        'FP32、原始分辨率、单尺度、不翻转；参数更新0、BN更新0。',note,
        '归一化张量置零与原始黑图分别定义；退化为自定义合成压力测试，不等同真实传感器故障。',
        '类别口径：MFNet9类；FMB15类全GT/14类全GT/14类忽略GT0分开；零并集IoU=0。',
        '条件 / 级别 / 角色 / 分组 / 指标 / mIoU(%)']
    text += [f'{r["condition"]} / {r["severity"]} / {r["role"]} / {r["group"]} / {r["scope"]} / {r["mIoU_percent"]:.4f}' for r in rows]
    import json
    text+=['分组汇总（比例；只汇总overall）：',json.dumps(aggregates,ensure_ascii=False,indent=2)]
    (out/'source_summary.txt').write_text('\n'.join(text)+'\n',encoding='utf-8')


def run(args):
    p,old,cases=load_protocol(args.protocol)
    # Block sealed execution BEFORE any dataset/checkpoint read unless freeze is provided.
    if p['phase']=='sealed' and (not args.freeze_record or not args.run_id):
        raise ValueError('封存协议暂不运行：冻结后提供--freeze-record与预登记--run-id')
    if p['phase']=='development' and (args.freeze_record or args.run_id):raise ValueError('开发评测不使用封存登记参数')
    meta=manifest(args.data)
    split=args.split or p.get('default_split',{}).get(meta['dataset'],'test')
    if p['phase']=='development' and split not in ('val','val_sub'):raise ValueError('开发协议只允许val/val_sub，禁止官方test调参')
    if p['phase']=='sealed' and split!='test':raise ValueError('封存活动固定官方test，不在val上预览')
    names=names_for_split(meta,split,args.split_file)
    if not names or len(set(names))!=len(names):raise ValueError('划分为空或ID重复')
    weight_sha=sha256(args.checkpoint);frozen=None;out=Path(args.output)
    checkpoint_meta=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    checkpoint_run=checkpoint_meta.get('run',{}) if isinstance(checkpoint_meta,dict) else {}
    checkpoint_arm=checkpoint_run.get('arm')
    if checkpoint_arm is not None and checkpoint_arm not in ARMS:
        raise ValueError('检查点包含未知arm，拒绝按原模型静默加载')
    checkpoint_seed=checkpoint_run.get('config',{}).get('seed',42)
    checkpoint_gate_architecture=gate_architecture_from_run(checkpoint_run)
    del checkpoint_meta
    if p['phase']=='sealed':
        frozen=read_json(args.freeze_record);copy=dict(frozen);saved=copy.pop('payload_sha256')
        if digest(copy)!=saved:raise ValueError('冻结登记payload校验失败')
        for key,expected in dict(stress_protocol_sha256=digest(p),dataset=meta['dataset'],manifest_sha256=meta['manifest_sha256'],
                split='test',generator_sha256=sha256(__file__),legacy_code_sha256=code_identity(),heldout_families_not_used_in_train_or_dev=True).items():
            if frozen.get(key)!=expected:raise ValueError(f'冻结登记不匹配: {key}')
        roster={r['run_id']:r['checkpoint_sha256'] for r in frozen['runs']}
        if roster.get(args.run_id)!=weight_sha:raise ValueError('run ID/权重未预先登记')
        if str(out.resolve())!=frozen['campaign_output']:raise ValueError('封存输出必须使用登记的同一评测活动目录')
        out=out/args.run_id
    identity=dict(arm=checkpoint_arm or 'CMX_B0',gate_architecture=checkpoint_gate_architecture,protocol=p['protocol'],protocol_sha256=digest(p),protocol_file_sha256=sha256(args.protocol),
        checkpoint_sha256=weight_sha,manifest_sha256=meta['manifest_sha256'],legacy_code_sha256=code_identity(),
        generator_sha256=sha256(__file__),split=split,split_ids_sha256=digest(names),
        split_file_sha256=sha256(args.split_file) if args.split_file else None,
        freeze_record_sha256=sha256(args.freeze_record) if args.freeze_record else None,run_id=args.run_id,
        cases=[list(c) for c in cases],precision='fp32',torch=str(torch.__version__),device_type=torch.device(args.device).type,
        inference=dict(scales=[1.0],horizontal_flip=False))
    if (out/'identity.json').exists():
        if not args.resume or read_json(out/'identity.json')!=identity:raise ValueError('输出已存在；仅同身份可--resume')
    elif out.exists() and any(out.iterdir()):raise ValueError('输出目录非空且无合法identity，拒绝覆盖')
    if args.verify_data:
        verified=dict(meta);verified['splits']={split:names};verify_files(args.data,verified,[split])
    out.mkdir(parents=True,exist_ok=True);immutable_json(out/'identity.json',identity)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True,warn_only=True);torch.manual_seed(p['seed'])
    model=build_model(len(meta['class_names']))
    if checkpoint_arm is not None:model=attach_variant(model,checkpoint_arm,checkpoint_seed,gate_architecture=checkpoint_gate_architecture)
    load_segmentation(model,args.checkpoint);model.to(args.device).eval()
    before=model_state_sha(model);reports=[]
    for name,level in cases:
        target=out/f'condition_{name}_{level}.json'
        if args.resume and target.exists():
            saved=read_json(target);report=saved['report']
            if saved['identity_sha256']!=digest(identity) or saved['report_sha256']!=digest(report):raise ValueError('条件结果身份/内容不匹配')
        else:
            report=evaluate_case(model,args.data,meta,names,p,old,name,level,args.device)
            write_json(target,dict(identity_sha256=digest(identity),report_sha256=digest(report),report=report))
        reports.append(report)
        print(f'{name}/{level}: {100*next(iter(report["groups"]["overall"].values()))["mIoU"]:.4f}%',flush=True)
    after=model_state_sha(model)
    if before!=after or any(m.training for m in model.modules()):raise RuntimeError('只读评测改变了模型状态')
    output_tables(out,reports,identity,meta,p)
    write_json(out/'state_audit.json',dict(before=before,after=after,parameter_updates=0,BN_updates=0))
    print('COMPLETE',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    f=sub.add_parser('freeze',help='W7方案/权重冻结后登记整个评测活动；不运行模型')
    f.add_argument('--data',required=True);f.add_argument('--protocol',default=str(ROOT/'protocols/sealed_unseen_v1.json'))
    f.add_argument('--method-spec',required=True,help='已冻结的训练/方法/选模方案文件')
    f.add_argument('--checkpoints',nargs='+',required=True,help='一次列全：baseline_seed42=path ours_seed42=path ...')
    f.add_argument('--campaign-output',required=True);f.add_argument('--output',required=True,help='新的冻结登记JSON')
    f.add_argument('--confirm-no-heldout-exposure',action='store_true')
    r=sub.add_parser('run',help='开发评测，或冻结后的封存评测')
    for arg in ('data','checkpoint','output'):r.add_argument('--'+arg,required=True)
    r.add_argument('--protocol',default=str(ROOT/'protocols/dev_stress_v1.json'))
    r.add_argument('--split',choices=['val','val_sub','test']);r.add_argument('--split-file')
    r.add_argument('--device',default='cuda:0');r.add_argument('--freeze-record');r.add_argument('--run-id')
    r.add_argument('--resume',action='store_true');r.add_argument('--verify-data',action='store_true')
    args=parser.parse_args();freeze(args) if args.action=='freeze' else run(args)


if __name__=='__main__':main()
