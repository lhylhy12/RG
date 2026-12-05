"""单模态参照FP32评测、train内嵌套温度/OOF r缓存、冻结教师审计与串行执行。"""
import argparse
import csv
import os
import sys
import subprocess
import tempfile
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from rgbt.common import digest,manifest,read_json,write_json,sha256
from rgbt.model import build_model,load_segmentation
from rgbt.data import load_pair
from rgbt.robustness import normalize
from rgbt.runtime import model_state_sha
from rgbt.augment import augmentation_probabilities
from rgbt.standalone import (Standalone,load_plan,local_code_sha,inference_setup,
                             evaluate_reference,predict_single,ECE)


def sealed_write(path,payload):write_json(path,dict(payload,payload_sha256=digest(payload)))


def sealed_read(path):
    v=read_json(path);h=v.pop('payload_sha256')
    if digest(v)!=h:raise ValueError('结果SHA校验不符: '+str(path))
    return v


def write_csv(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def load_reference(path,meta,plan=None,fold=None,modality=None,require_final=False):
    raw=torch.load(path,map_location='cpu',weights_only=True);run=raw.get('run',{})
    if run.get('reference_type')!='standalone_mit_b2_v1' or run.get('benchmark_only') is not False:
        raise ValueError('不是正式独立参照检查点')
    protocol=read_json(ROOT/'protocols/robust_v1.json')
    if run.get('protocol_sha256')!=digest(protocol) or run.get('code_sha256')!=local_code_sha():raise ValueError('参照代码/归一化协议不符')
    if run['manifest_sha256']!=meta['manifest_sha256'] or run['config']['epochs']!=500 or run['config']['seed']!=42:
        raise ValueError('参照数据/预算/seed不符')
    if modality and run['modality']!=modality:raise ValueError('参照模态不匹配')
    if fold is not None:
        f=plan['folds'][str(fold)]
        if run.get('role')!='oof' or run.get('fold')!=fold or run['split_plan_sha256']!=plan['payload_sha256']:
            raise ValueError('OOF模型折/计划身份不符')
        if run['trained_ids']!=f['inner_train_ids'] or run['calibration_ids']!=f['inner_cal_ids']:
            raise ValueError('OOF训练或校准清单不符')
        if set(run['trained_ids']) & set(f['target_ids']):raise ValueError('目标折进入训练')
    elif run.get('role')!='standalone' or set(run['trained_ids'])!=set(meta['splits']['train']):
        raise ValueError('不是全train独立参照')
    if require_final and raw['epoch']!=500:raise ValueError('OOF必须固定epoch500，不能选择inner_cal最优轮次')
    model=Standalone();model.load_state_dict(raw['model'],strict=True)
    return model,run,raw['epoch']


def identity(checkpoint,meta,extra):
    return dict(checkpoint_sha256=sha256(checkpoint),manifest_sha256=meta['manifest_sha256'],
                implementation_sha256=local_code_sha(),**extra)


def evaluate(args):
    meta=manifest(args.data);protocol=read_json(ROOT/'protocols/robust_v1.json')
    model,run,epoch=load_reference(args.checkpoint,meta)
    inference_setup();model.to(args.device).eval();before=model_state_sha(model)
    metrics=evaluate_reference(model,args.data,meta['splits']['val'],run['modality'],protocol,args.device)
    if model_state_sha(model)!=before:raise RuntimeError('只读参照评测改变state')
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    payload={'identity':identity(args.checkpoint,meta,{'role':'standalone_val','precision':'fp32','scales':[1.0],'flip':False}),
             'epoch':epoch,'modality':run['modality'],'samples':len(meta['splits']['val']),'mIoU9':metrics,'state_sha256':before}
    sealed_write(out/'source_report.json',payload)
    lines=[f"独立{run['modality']}参照；MFNet val{len(meta['splits']['val'])}；epoch={epoch}；FP32/原图/SS无翻转",
           f"mIoU9={100*metrics['mIoU']:.4f}%"]
    lines += [f'{name}: {100*v:.4f}%' for name,v in zip(meta['class_names'],metrics['IoU_per_class'])]
    (out/'source_summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8');print('\n'.join(lines),flush=True)


@torch.inference_mode()
def nll_derivatives(records,beta,device):
    loss=grad=hessian=0.;count=0
    for file in records:
        logits=np.load(str(file)+'.logits.npy',mmap_mode='r');labels=np.load(str(file)+'.gt.npy',mmap_mode='r')
        for start in range(0,len(labels),131072):
            y=torch.as_tensor(np.array(labels[start:start+131072]),device=device,dtype=torch.long)
            z=torch.as_tensor(np.array(logits[start:start+131072]),device=device,dtype=torch.float64)
            valid=(y>=0)&(y<9);z=z[valid];y=y[valid]
            if not len(y):continue
            scaled=z*beta;p=torch.softmax(scaled,1);mean=(p*z).sum(1);zy=z.gather(1,y[:,None])[:,0]
            loss+=float((torch.logsumexp(scaled,1)-scaled.gather(1,y[:,None])[:,0]).sum())
            grad+=float((mean-zy).sum());hessian+=float((p*(z-mean[:,None]).square()).sum())
            count+=len(y)
    if not count:raise ValueError('inner_cal没有有效像素')
    return loss/count,grad/count,hessian/count,count


def fit_temperature(records,device):
    # NLL对正逆温度beta=1/T凸。全有效像素精确求和，无前景重加权或像素子采样。
    low,high=1e-4,1e4;beta=1.;trace=[];converged=False;boundary=False
    for _ in range(45):
        loss,g,h,n=nll_derivatives(records,beta,device)
        trace.append({'beta':beta,'T':1/beta,'NLL':loss,'gradient':g,'hessian':h})
        print(f'temperature iteration={len(trace)} T={1/beta:.6f} NLL={loss:.7f} valid_pixels={n}',flush=True)
        if abs(g)<1e-7:converged=True;break
        if g>0:high=beta
        else:low=beta
        candidate=beta-g/max(h,1e-14)
        if not low<candidate<high:
            candidate=(low+beta)/2 if g>0 else min(high,(beta+high)/2,2*beta)
        if abs(candidate-beta)<1e-7*max(1,beta):converged=True;break
        beta=candidate
    boundary=beta<1.01e-4 or beta>9900
    if not converged:raise RuntimeError('温度拟合未收敛，不生成可误用的r缓存')
    return {'temperature':1/beta,'positive_beta':beta,'converged':converged,'boundary':boundary,
            'temperature_search_limits':[1e-4,1e4],'objective':'sum valid pixel CE / count; GT0 included, ignore255 excluded; no weighting',
            'valid_pixels':n,'NLL_uncalibrated':nll_derivatives(records,1.,device)[0],
            'NLL_calibrated':nll_derivatives(records,beta,device)[0],'trace':trace}


@torch.inference_mode()
def calibration_ece(records,temperature,device):
    before=ECE();after=ECE()
    for file in records:
        z=torch.from_numpy(np.load(str(file)+'.logits.npy')).to(device)
        gt=np.load(str(file)+'.gt.npy')
        for t,tracker in [(1.,before),(temperature,after)]:
            p=torch.softmax(z/t,1);conf,pred=p.max(1)
            tracker.add(conf.cpu().numpy(),pred.cpu().numpy()==gt,gt)
    return {'before':before.export(),'after':after.export(),'grouping':'GT1..8 foreground; GT0 background; top-label max-probability confidence',
            'scope':'inner_cal used for temperature fit; these ECE values are in-calibration diagnostics'}


def calibrate_cache(args):
    meta=manifest(args.data);plan=load_plan(args.split_plan,meta);f=plan['folds'][str(args.fold)]
    protocol=read_json(ROOT/'protocols/robust_v1.json')
    model,run,epoch=load_reference(args.checkpoint,meta,plan,args.fold,args.modality,True)
    ident=identity(args.checkpoint,meta,{'plan_sha256':plan['payload_sha256'],'fold':args.fold,'modality':args.modality,'epoch':epoch,
                                     'calibration_ids_sha256':digest(f['inner_cal_ids']),'target_ids_sha256':digest(f['target_ids'])})
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True);idxpath=out/'cache_index.json';tpath=out/'temperature.json'
    if idxpath.exists():
        old=sealed_read(idxpath)
        if old['identity']!=ident or old['temperature_result_sha256']!=sha256(tpath) or sealed_read(tpath)['identity']!=ident:raise ValueError('r缓存/温度身份不匹配')
        for item,entry in old['images'].items():
            if sha256(out/entry['file'])!=entry['sha256']:raise ValueError('r文件SHA不符')
        if set(old['images'])!=set(f['target_ids']):raise ValueError('r缓存未完整覆盖目标折')
        print('REUSED complete OOF cache',args.fold,args.modality,flush=True);return
    inference_setup();model.to(args.device).eval();before=model_state_sha(model)
    if tpath.exists():
        temp=sealed_read(tpath)
        if temp['identity']!=ident:raise ValueError('温度结果身份不匹配')
    else:
        with tempfile.TemporaryDirectory(prefix='inner_cal_logits_',dir=out) as tmp:
            records=[]
            for i,item in enumerate(f['inner_cal_ids']):
                for folder in [('RGB' if args.modality=='rgb' else 'Thermal'),'Label']:
                    if sha256(Path(args.data)/folder/(item+'.png'))!=meta['samples'][item]['sha256'][folder]:raise ValueError('inner_cal图像/GT SHA不符')
                logits,gt=predict_single(model,args.data,item,args.modality,protocol,args.device)
                file=Path(tmp)/item;records.append(file)
                np.save(str(file)+'.logits.npy',logits.permute(1,2,0).reshape(-1,9).cpu().numpy())
                np.save(str(file)+'.gt.npy',gt.reshape(-1))
                if i%20==0:print('inner_cal logits',i+1,len(f['inner_cal_ids']),flush=True)
            temp={'identity':ident,**fit_temperature(records,args.device)}
            temp['ECE']=calibration_ece(records,temp['temperature'],args.device)
            sealed_write(tpath,temp)
    if not temp['converged'] or temp['temperature']<=0 or temp['NLL_calibrated']>temp['NLL_uncalibrated']+1e-7:raise ValueError('无效温度或NLL恶化')
    entries={};target_ece=ECE();target_raw_ece=ECE()
    with torch.inference_mode():
        for i,item in enumerate(f['target_ids']):
            # GT只在预测完成后取真实类别概率，不输入网络。
            for folder in [('RGB' if args.modality=='rgb' else 'Thermal'),'Label']:
                if sha256(Path(args.data)/folder/(item+'.png'))!=meta['samples'][item]['sha256'][folder]:raise ValueError('目标图/GT SHA不符')
            logits,gt=predict_single(model,args.data,item,args.modality,protocol,args.device)
            valid=(gt>=0)&(gt<9);p=torch.softmax(logits/temp['temperature'],0)
            y=torch.from_numpy(np.where(valid,gt,0).astype(np.int64)).to(args.device)
            r=p.gather(0,y[None])[0].cpu().numpy().astype(np.float32);r[~valid]=np.nan
            confidence,pred=p.max(0);target_ece.add(confidence.cpu().numpy(),pred.cpu().numpy()==gt,gt)
            rawp=torch.softmax(logits,0);rc,rp=rawp.max(0);target_raw_ece.add(rc.cpu().numpy(),rp.cpu().numpy()==gt,gt)
            file=item+'.npz';tmpfile=out/(file+'.tmp')
            with tmpfile.open('wb') as h:np.savez_compressed(h,r=r)
            os.replace(tmpfile,out/file)
            entries[item]={'file':file,'sha256':sha256(out/file),'shape':list(gt.shape),'dtype':'float32','fold':args.fold,
                           'label_sha256':meta['samples'][item]['sha256']['Label']}
            if i%25==0:print('OOF target',args.fold,args.modality,i+1,len(f['target_ids']),flush=True)
    if model_state_sha(model)!=before:raise RuntimeError('温度/缓存前向改变了参照state')
    result={'identity':ident,'temperature':temp['temperature'],'temperature_result_sha256':sha256(tpath),
            'images':entries,'training_ids':run['trained_ids'],'calibration_ids':f['inner_cal_ids'],
            'target_ECE_before':target_raw_ece.export(),'target_ECE_after':target_ece.export(),
            'state_before':before,'state_after':model_state_sha(model),'ignore255':'NaN r; excluded from all metrics'}
    sealed_write(idxpath,result)


def load_oof_indices(root,meta,plan):
    result={m:{} for m in ['rgb','thermal']}
    for k in range(3):
        for modality in result:
            folder=Path(root)/f'fold{k}'/modality
            idx=sealed_read(folder/'cache_index.json');f=plan['folds'][str(k)]
            ident=idx['identity']
            if ident.get('implementation_sha256')!=local_code_sha() or ident['plan_sha256']!=plan['payload_sha256'] or ident['manifest_sha256']!=meta['manifest_sha256'] or ident['fold']!=k or ident['modality']!=modality:
                raise ValueError('OOF缓存跨数据/折/模态身份不符')
            temp=sealed_read(folder/'temperature.json')
            if sha256(folder/'temperature.json')!=idx['temperature_result_sha256'] or temp['identity']!=ident:raise ValueError('缓存温度身份不符')
            if idx['training_ids']!=f['inner_train_ids'] or idx['calibration_ids']!=f['inner_cal_ids'] or set(idx['images'])!=set(f['target_ids']):
                raise ValueError('缓存嵌套清单不符')
            for item,entry in idx['images'].items():
                if item in result[modality]:raise ValueError('一个train样本有多个OOF预测')
                result[modality][item]=(folder,entry)
    if any(set(v)!=set(meta['splits']['train']) for v in result.values()):raise ValueError('OOF没有完整覆盖train784')
    return result


def counts_for(gt,confident_correct,r):
    valid=(gt>=0)&(gt<9)
    event=valid&confident_correct&(r<.1)
    return np.stack([np.bincount(gt[valid],minlength=9),np.bincount(gt[valid&confident_correct],minlength=9),np.bincount(gt[event],minlength=9)])


def count_rows(counts,label,modality,scene,names):
    rows=[]
    for cat,ids in [('foreground_all',list(range(1,9)))]+[(name,[i]) for i,name in enumerate(names)]:
        total,teacher,event=counts[:,ids].sum(1)
        rows.append({'teacher':label,'reference_modality':modality,'scene':scene,'class':cat,'GT_pixels':int(total),
                     'teacher_correct_conf_gt0p9_pixels':int(teacher),'event_pixels':int(event),
                     'event_fraction_of_GT':float(event/total) if total else None,
                     'event_fraction_of_teacher_correct_highconf':float(event/teacher) if teacher else None})
    return rows


def checked_teacher(path,label,meta,protocol):
    raw=torch.load(path,map_location='cpu',weights_only=True);run=raw['run'];cfg=run['config']
    if (cfg.get('dataset'),cfg.get('classes'),cfg.get('seed'),cfg.get('epochs'))!=('mfnet',9,42,500) or run.get('protocol_sha256')!=digest(protocol):raise ValueError('教师预算/归一化协议不符')
    if run.get('benchmark_only') is not False or run.get('manifest_sha256')!=meta['manifest_sha256'] or 'val_mIoU9' not in raw:
        raise ValueError('教师不是对应数据的正式best')
    if label=='B0' and ('strong_augment' in cfg or run.get('arm') not in (None,'B0')):raise ValueError('主教师必须原B0 CMX-Clean')
    if label=='B1_moddrop' and (run.get('arm')!='B1' or augmentation_probabilities(cfg['strong_augment'])!={'clean':.8,'rgb_only':.1,'thermal_only':.1,'global':0.,'local':0.}):raise ValueError('附教师不是B1_moddrop')
    return raw


@torch.inference_mode()
def teacher_audit(args):
    meta=manifest(args.data);plan=load_plan(args.split_plan,meta);indices=load_oof_indices(args.cache_root,meta,plan)
    protocol=read_json(ROOT/'protocols/robust_v1.json');out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    inference_setup();idblock={x:b for b in plan['blocks'] for x in b['ids']}
    teachers={'B0':args.b0_checkpoint}
    if args.moddrop_checkpoint:teachers['B1_moddrop']=args.moddrop_checkpoint
    results={};allrows=[]
    for label,path in teachers.items():
        raw=checked_teacher(path,label,meta,protocol)
        model=build_model(9);model.load_state_dict(raw['model'],strict=True);del raw
        model.to(args.device).eval();before=model_state_sha(model)
        counts={m:{} for m in ['rgb','thermal']}
        for n,item in enumerate(meta['splits']['train']):
            for folder in ['RGB','Thermal','Label']:
                if sha256(Path(args.data)/folder/(item+'.png'))!=meta['samples'][item]['sha256'][folder]:raise ValueError('教师train图像/GT SHA不符')
            rgb,thermal,gt=load_pair(args.data,item)
            logits=model(*(torch.from_numpy(normalize(x,protocol)[None]).to(args.device) for x in [rgb,thermal]))[0]
            if not torch.isfinite(logits).all():raise FloatingPointError('教师logits非有限')
            p=torch.softmax(logits,0);conf,pred=p.max(0)
            correct=(pred.cpu().numpy()==gt)&(conf.cpu().numpy()>.9)
            for modality in counts:
                folder,e=indices[modality][item];file=folder/e['file']
                if sha256(file)!=e['sha256'] or sha256(Path(args.data)/'Label'/(item+'.png'))!=e['label_sha256']:
                    raise ValueError('r或GT文件SHA不符')
                with np.load(file) as data:r=data['r']
                valid=(gt>=0)&(gt<9)
                if r.shape!=gt.shape or not np.isfinite(r[valid]).all() or (r[valid]<0).any() or (r[valid]>1).any():raise ValueError('r张量非法')
                c=counts_for(gt,correct,r)
                for scene in ['overall',idblock[item]['block_id'],'day' if item.endswith('D') else 'night',f'fold{idblock[item]["outer_fold"]}']:
                    counts[modality].setdefault(scene,np.zeros((3,9),np.int64));counts[modality][scene]+=c
            if n%50==0:print('teacher',label,n+1,len(meta['splits']['train']),flush=True)
        after=model_state_sha(model)
        if after!=before:raise RuntimeError('冻结教师state改变')
        rows=[]
        for modality,groups in counts.items():
            for scene,c in groups.items():rows+=count_rows(c,label,modality,scene,meta['class_names'])
        allrows+=rows;results[label]={'checkpoint_sha256':sha256(path),'rows':rows,'state_before':before,'state_after':after,'parameter_updates':0,'BN_updates':0}
        del model
    payload={'protocol':'mfnet_teacher_oof_reference_event_v1','manifest_sha256':meta['manifest_sha256'],'plan_sha256':plan['payload_sha256'],
             'definition':'teacher argmax==GT AND teacher maxprob>0.9 AND OOF calibrated p(GT)<0.1',
             'primary_denominator':'all GT foreground pixels for foreground_all, all GT class pixels for each class',
             'scope':'train only; teacher trained on these pixels, reference trained on smaller inner folds; empirical low-reference-probability event, not impossibility proof',
             'scene_grouping':plan['grouping'],'adjacency_risk':plan['residual_risk'],'results':results}
    sealed_write(out/'source_report.json',payload);write_csv(out/'event_rates.csv',allrows)
    lines=['冻结教师与嵌套OOF单模态参照；MFNet train784；严格阈值conf>0.9、r<0.1',
           '主分母=对应GT像素；另列教师正确高置信子集分母。教师为train内已训练模型，非泛化上限。',
           '教师 / 参照模态 / 类别 / 事件像素 / GT像素 / GT占比(%) / 教师正确高置信子集占比(%)']
    for r in allrows:
        if r['scene']=='overall':
            def pct(v):return f'{100*v:.6f}' if v is not None else 'NA'
            lines.append(f"{r['teacher']} / {r['reference_modality']} / {r['class']} / {r['event_pixels']} / {r['GT_pixels']} / {pct(r['event_fraction_of_GT'])} / {pct(r['event_fraction_of_teacher_correct_highconf'])}")
    lines+=['完整昼夜、fold与连续代理块分布见event_rates.csv。','COMPLETE']
    (out/'source_summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8');print('\n'.join(lines),flush=True)


def campaign(args):
    """顺序执行8个正式训练及其评测，不向服务器发送任务；本命令在用户服务器运行。"""
    meta=manifest(args.data);plan=load_plan(args.split_plan,meta);out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    cfg=read_json(args.config)
    if args.nproc_per_node<1 or cfg['global_batch']%args.nproc_per_node:raise ValueError('总BS必须整除正进程数')
    if sha256(args.pretrained)!=cfg['pretrained_sha256']:raise ValueError('ImageNet预训练SHA不符')
    protocol=read_json(ROOT/'protocols/robust_v1.json')
    for label,path in [('B0',args.b0_checkpoint)]+([('B1_moddrop',args.moddrop_checkpoint)] if args.moddrop_checkpoint else []):
        checked=checked_teacher(path,label,meta,protocol);del checked
    print('PRECHECK: pretrained, nested plan and teacher identities passed',flush=True)
    def launch(command):
        print('RUN:', ' '.join(map(str,command)),flush=True)
        subprocess.run(list(map(str,command)),cwd=ROOT,check=True)
    def train_one(modality,fold):
        folder=out/'models'/('full' if fold is None else f'fold{fold}')/modality
        final=folder/'last_ep500.pth'
        if final.exists():
            raw=torch.load(final,map_location='cpu',weights_only=True)
            run=raw['run']
            expected='standalone' if fold is None else 'oof'
            if raw['epoch']!=500 or run['role']!=expected or run['modality']!=modality or run['fold']!=fold or run['config_sha256']!=digest(cfg) or run['manifest_sha256']!=meta['manifest_sha256'] or run['code_sha256']!=local_code_sha() or run['world_size']!=args.nproc_per_node:
                raise ValueError('已完成训练身份不符，不能静默复用')
            if fold is not None and run['split_plan_sha256']!=plan['payload_sha256']:raise ValueError('已完成OOF计划不符')
            del raw
            print('REUSED final500',folder,flush=True)
            return folder
        cmd=[sys.executable,'-m','torch.distributed.run',f'--nproc_per_node={args.nproc_per_node}',f'--master_port={args.master_port}',
             'train_standalone.py','--config',args.config,'--modality',modality,'--data',args.data,'--pretrained',args.pretrained,'--output',folder,'--verify-data']
        if fold is not None:cmd+=['--fold',str(fold),'--split-plan',args.split_plan]
        if (folder/'last.pth').exists():cmd+=['--resume',folder/'last.pth']
        launch(cmd)
        if not final.exists():raise RuntimeError('训练没有产生正式last_ep500检查点，停止后续')
        return folder
    for modality in ['rgb','thermal']:
        folder=train_one(modality,None)
        launch([sys.executable,'tools/standalone_oof.py','evaluate','--data',args.data,'--checkpoint',folder/'best_clean_val.pth','--output',out/'standalone_val'/modality,'--device',args.device])
    for k in range(3):
        for modality in ['rgb','thermal']:
            folder=train_one(modality,k)
            launch([sys.executable,'tools/standalone_oof.py','calibrate-cache','--data',args.data,'--split-plan',args.split_plan,
                    '--fold',str(k),'--modality',modality,'--checkpoint',folder/'last_ep500.pth','--output',out/'oof'/f'fold{k}'/modality,'--device',args.device])
    cmd=[sys.executable,'tools/standalone_oof.py','teacher-audit','--data',args.data,'--split-plan',args.split_plan,'--cache-root',out/'oof',
         '--b0-checkpoint',args.b0_checkpoint,'--output',out/'teacher_audit','--device',args.device]
    if args.moddrop_checkpoint:cmd+=['--moddrop-checkpoint',args.moddrop_checkpoint]
    launch(cmd)
    calibration=[];summaries=[]
    for modality in ['rgb','thermal']:
        summaries.append((out/'standalone_val'/modality/'source_summary.txt').read_text(encoding='utf-8'))
    for k in range(3):
        for modality in ['rgb','thermal']:
            folder=out/'oof'/f'fold{k}'/modality;t=sealed_read(folder/'temperature.json');idx=sealed_read(folder/'cache_index.json')
            row={'fold':k,'modality':modality,'inner_train':len(plan['folds'][str(k)]['inner_train_ids']),
                 'inner_cal':len(plan['folds'][str(k)]['inner_cal_ids']),'target':len(plan['folds'][str(k)]['target_ids']),
                 'T_cal':t['temperature'],'NLL_before':t['NLL_uncalibrated'],'NLL_after':t['NLL_calibrated'],'boundary':t['boundary']}
            for group in ['foreground','background']:
                for when in ['before','after']:row[f'inner_cal_{group}_ECE_{when}']=t['ECE'][when][group]['ECE']
                row[f'OOF_{group}_ECE_before']=idx['target_ECE_before'][group]['ECE'];row[f'OOF_{group}_ECE_after']=idx['target_ECE_after'][group]['ECE']
            calibration.append(row)
    write_csv(out/'calibration_metrics.csv',calibration)
    summaries.append('温度校准（全有效像素NLL；ECE按GT前景/背景分组，数值为比例）')
    for r in calibration:
        summaries.append(f"fold{r['fold']} {r['modality']} T={r['T_cal']:.6f} NLL={r['NLL_before']:.6f}->{r['NLL_after']:.6f} FG ECE={r['inner_cal_foreground_ECE_before']:.6f}->{r['inner_cal_foreground_ECE_after']:.6f} BG ECE={r['inner_cal_background_ECE_before']:.6f}->{r['inner_cal_background_ECE_after']:.6f}")
    summaries.append((out/'teacher_audit/source_summary.txt').read_text(encoding='utf-8'))
    summaries.append('COMPLETE')
    (out/'source_summary.txt').write_text('\n'.join(summaries)+'\n',encoding='utf-8')
    sealed_write(out/'campaign_report.json',{'plan_sha256':plan['payload_sha256'],'manifest_sha256':meta['manifest_sha256'],'implementation_sha256':local_code_sha(),
                 'calibration':calibration,'teacher_report_sha256':sha256(out/'teacher_audit/source_report.json'),
                 'full_reference_reports':{m:sha256(out/'standalone_val'/m/'source_report.json') for m in ['rgb','thermal']}})
    print('COMPLETE campaign',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);subs=p.add_subparsers(dest='action',required=True)
    for action in ['evaluate','calibrate-cache','teacher-audit','campaign']:
        sub=subs.add_parser(action);sub.add_argument('--data',required=True);sub.add_argument('--output',required=True);sub.add_argument('--device',default='cuda:0')
        if action in ['evaluate','calibrate-cache']:sub.add_argument('--checkpoint',required=True)
        if action!='evaluate':sub.add_argument('--split-plan',required=True)
        if action=='calibrate-cache':
            sub.add_argument('--fold',type=int,choices=[0,1,2],required=True);sub.add_argument('--modality',choices=['rgb','thermal'],required=True)
        if action in ['teacher-audit','campaign']:
            sub.add_argument('--b0-checkpoint',required=True);sub.add_argument('--moddrop-checkpoint')
        if action=='teacher-audit':sub.add_argument('--cache-root',required=True)
        if action=='campaign':
            sub.add_argument('--pretrained',required=True);sub.add_argument('--config',required=True)
            sub.add_argument('--nproc-per-node',type=int,default=2);sub.add_argument('--master-port',type=int,default=29513)
    args=p.parse_args()
    if args.action=='evaluate':evaluate(args)
    elif args.action=='calibrate-cache':calibrate_cache(args)
    elif args.action=='teacher-audit':teacher_audit(args)
    else:campaign(args)
    print('COMPLETE',flush=True)


if __name__=='__main__':main()
