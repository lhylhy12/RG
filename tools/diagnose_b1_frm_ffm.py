"""冻结B1：五项FRM cut_s12与FFM残差支路2x2诊断；不训练、不读test。"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch

from rgbt.common import digest,manifest,read_json,sha256,write_json
from rgbt.data import load_pair,verify_files
from rgbt.model import build_model,load_segmentation
from rgbt.robustness import confusion,corrupt,score
from rgbt.runtime import code_identity,model_state_sha
from diagnose_early_contamination import (FRMProbe,feature_metrics,predict,events,
    baseline_expectations,clean_preflight,append_image,resume_images,write_csv)

CASES=(('thermal_only',0,'rgb','thermal'),('rgb_only',0,'thermal','rgb'),
       ('motion_blur',3,'rgb','thermal'),('low_light',3,'rgb','thermal'),
       ('thermal_noise',3,'thermal','rgb'))
FFM_PROFILES=('native','ffm_cp0_ce1','ffm_cp1_ce0','ffm_cp0_ce0')
CLEAN_PROFILES=('native','cut_s12_rgb','cut_s12_thermal',*FFM_PROFILES[1:])


def spec(profile):
    if profile=='native':return dict(arm='native',cross_on=1,channel_on=1,healthy=None)
    if profile.startswith('cut_s12_'):
        return dict(arm='cut_s12',cross_on=1,channel_on=1,healthy=profile.removeprefix('cut_s12_'))
    if profile in FFM_PROFILES:
        return dict(arm='ffm',cross_on=int(profile[6]),channel_on=int(profile[10]),healthy=None)
    raise ValueError('未知诊断profile: '+profile)


def case_profiles(healthy):
    return ('native','cut_s12_'+healthy,*FFM_PROFILES[1:])


class FFMZero:
    """只hook指定支路返回值，不改参数、残差投影、LayerNorm/BN或其他阶段。"""
    def __init__(self,model,cross_on,channel_on,stages=(1,2),cross_target='residual'):
        self.model=model;self.cross_on=cross_on;self.channel_on=channel_on
        self.stages=stages;self.cross_target=cross_target;self.handles=[]
        if cross_target not in ('residual','attention'):raise ValueError('未知CrossPath清零位置')

    @staticmethod
    def zero_tensor(module,inputs,output):
        if not isinstance(output,torch.Tensor):raise ValueError('支路返回类型改变')
        return torch.zeros_like(output)

    @staticmethod
    def zero_pair(module,inputs,output):
        if not isinstance(output,tuple) or len(output)!=2:raise ValueError('cross_attn必须返回双流tuple')
        return tuple(torch.zeros_like(value) for value in output)

    def __enter__(self):
        try:
            for stage in self.stages:
                ffm=self.model.backbone.FFMs[stage-1]
                if not self.cross_on:
                    if self.cross_target=='residual':
                        for branch in (ffm.cross.end_proj1,ffm.cross.end_proj2):
                            self.handles.append(branch.register_forward_hook(self.zero_tensor))
                    else:self.handles.append(ffm.cross.cross_attn.register_forward_hook(self.zero_pair))
                if not self.channel_on:
                    self.handles.append(ffm.channel_emb.channel_embed.register_forward_hook(self.zero_tensor))
        except BaseException:
            self.__exit__(None,None,None);raise
        return self

    def __exit__(self,*unused):
        for handle in self.handles:handle.remove()
        self.handles.clear()


def hook_identity(model):
    return {name:[len(m._forward_pre_hooks),len(m._forward_hooks)] for name,m in model.named_modules()}


def bn_counters(model):
    return {name:int(value) for name,value in model.named_buffers() if name.endswith('num_batches_tracked')}


def drift_only(entries):
    return [{key:row[key] for key in ('stage','position','stream','reference','relative_l2')} for row in entries]


@torch.inference_mode()
def evaluate_image(model,rgb,thermal,gt,protocol,sample_id,device,stages,cross_target):
    records=[];clean_features={};native_clean_pred=None
    a,b=corrupt(rgb,thermal,protocol,'mfnet',sample_id,'clean',0)
    a,b=(torch.from_numpy(x[None]).to(device) for x in (a,b))
    for profile in CLEAN_PROFILES:
        settings=spec(profile)
        with FFMZero(model,settings['cross_on'],settings['channel_on'],stages,cross_target):
            if settings['arm'] in ('native','cut_s12'):
                with FRMProbe(model,settings['arm'],settings['healthy']) as probe:pred=predict(model,a,b)
                clean_features[profile]=probe.features
            else:pred=predict(model,a,b)
        if profile=='native':native_clean_pred=pred
        drift=[]
        if profile in clean_features:
            for key,tensor in clean_features[profile].items():
                stage,position,stream=key
                if settings['healthy'] in (None,stream):
                    drift.append(dict(stage=stage,position=position,stream=stream,reference='native_clean',
                        relative_l2=feature_metrics(tensor,clean_features['native'][key])['relative_l2']))
        records.append(dict(kind='clean',profile=profile,condition='clean',severity=0,damaged='none',
            healthy=settings['healthy'] or 'both',**{k:settings[k] for k in ('arm','cross_on','channel_on')},
            confusion_matrix=confusion(gt,pred,9).tolist(),drift=drift,
            paired_events_vs_native=events(gt,native_clean_pred,pred)))
    for condition,severity,damaged,healthy in CASES:
        x,y=corrupt(rgb,thermal,protocol,'mfnet',sample_id,condition,severity)
        x,y=(torch.from_numpy(t[None]).to(device) for t in (x,y));native_pred=None
        for profile in case_profiles(healthy):
            settings=spec(profile);drift=[]
            with FFMZero(model,settings['cross_on'],settings['channel_on'],stages,cross_target):
                if settings['arm'] in ('native','cut_s12'):
                    references={'native_clean':clean_features['native'],'matched_clean':clean_features[profile]}
                    with FRMProbe(model,settings['arm'],healthy,references) as probe:pred=predict(model,x,y)
                    drift=drift_only(probe.drift)
                else:pred=predict(model,x,y)
            if profile=='native':native_pred=pred
            records.append(dict(kind='damaged',profile=profile,condition=condition,severity=severity,
                damaged=damaged,healthy=healthy,**{k:settings[k] for k in ('arm','cross_on','channel_on')},
                confusion_matrix=confusion(gt,pred,9).tolist(),drift=drift,
                paired_events_vs_native=events(gt,native_pred,pred)))
    return dict(sample_id=sample_id,records=records)


class Accumulator:
    def __init__(self):self.rows={};self.features={};self.sample_count=0

    def add(self,image):
        expected={('clean',p,'clean',0) for p in CLEAN_PROFILES}
        expected|={('damaged',p,c,s) for c,s,_,h in CASES for p in case_profiles(h)}
        actual=[tuple(r[k] for k in ('kind','profile','condition','severity')) for r in image['records']]
        if len(actual)!=len(expected) or set(actual)!=expected:raise ValueError('逐图诊断单元缺失/重复/超出五项')
        self.sample_count+=1
        for record in image['records']:
            key=record['profile'],record['condition'],record['severity']
            target=self.rows.setdefault(key,{**{k:record[k] for k in ('kind','profile','condition','severity','arm','cross_on','channel_on','damaged','healthy')},
                'hist':np.zeros((9,9),np.int64),'samples':0,'events':dict(changed=0,corrected=0,harmed=0)})
            hist=np.asarray(record['confusion_matrix'])
            if hist.shape!=(9,9) or (hist<0).any() or not np.array_equal(hist,hist.astype(np.int64)):
                raise ValueError('非法混淆矩阵')
            target['hist']+=hist.astype(np.int64);target['samples']+=1
            for k,v in record['paired_events_vs_native'].items():target['events'][k]+=v
            for feature in record['drift']:
                fkey=key+tuple(feature[k] for k in ('reference','stage','position','stream'))
                agg=self.features.setdefault(fkey,dict(total=0.,count=0))
                value=feature['relative_l2']
                if value is not None:
                    if not np.isfinite(value):raise ValueError('非有限relL2')
                    agg['total']+=value;agg['count']+=1

    def find(self,profile,condition,severity=0):return self.rows[profile,condition,severity]


def comparison_rows(acc,classes):
    rows=[];clean_native=100*score(acc.find('native','clean')['hist'])['mIoU']
    for base in acc.rows.values():
        metric=score(base['hist']);value=100*metric['mIoU']
        native=100*score(acc.find('native',base['condition'],base['severity'])['hist'])['mIoU']
        own_clean=100*score(acc.find(base['profile'],'clean')['hist'])['mIoU']
        row={k:base[k] for k in ('kind','profile','condition','severity','arm','cross_on','channel_on','damaged','healthy')}
        row.update(sample_count=base['samples'],mIoU9_percent=value,delta_vs_native_pp=value-native,
            own_clean_mIoU9_percent=own_clean,clean_delta_vs_native_pp=own_clean-clean_native,
            clean_adjusted_rebound_pp=(value-native)-(own_clean-clean_native),
            **base['events'],net_correct=base['events']['corrected']-base['events']['harmed'])
        row.update({f'IoU_{name}_percent':100*x for name,x in zip(classes,metric['IoU_per_class'])})
        rows.append((row,metric))
    return rows


def feature_rows(acc):
    rows=[]
    for key,value in acc.features.items():
        base=acc.rows[key[:3]];reference,stage,position,stream=key[3:]
        row={k:base[k] for k in ('kind','profile','condition','severity','healthy')}
        row.update(reference=reference,stage=stage,position=position,stream=stream,
            relative_l2=value['total']/value['count'] if value['count'] else None,
            valid_images=value['count'],sample_count=base['samples'])
        rows.append(row)
    return rows


def factorial_rows(index):
    rows=[]
    for c,s in [('clean',0)]+[(c,s) for c,s,_,_ in CASES]:
        r11=index['native',c,s];r01=index['ffm_cp0_ce1',c,s]
        r10=index['ffm_cp1_ce0',c,s];r00=index['ffm_cp0_ce0',c,s]
        values=[r['mIoU9_percent'] for r in (r11,r01,r10,r00)]
        rows.append(dict(condition=c,severity=s,cp1_ce1=values[0],cp0_ce1=values[1],cp1_ce0=values[2],cp0_ce0=values[3],
            cp0_ce1_delta_pp=values[1]-values[0],cp1_ce0_delta_pp=values[2]-values[0],cp0_ce0_delta_pp=values[3]-values[0],
            interaction_pp=values[0]-values[1]-values[2]+values[3]))
    clean=rows[0]['interaction_pp']
    for row in rows:row['clean_adjusted_interaction_pp']=row['interaction_pp']-clean
    return rows


def write_report(out,acc,meta,identity,preflight,audit,seconds):
    segmentation=comparison_rows(acc,meta['class_names']);features=feature_rows(acc)
    index={(r['profile'],r['condition'],r['severity']):r for r,_ in segmentation}
    factorial=factorial_rows(index)
    write_csv(out/'segmentation.csv',[row for row,_ in segmentation]);write_csv(out/'feature_drift.csv',features)
    write_csv(out/'ffm_factorial.csv',factorial)
    write_json(out/'source_report.json',dict(protocol=identity['protocol'],identity=identity,sample_count=acc.sample_count,
        preview_only=bool(identity['limit']),elapsed_seconds=seconds,clean_preflight=score(preflight),state_audit=audit,
        class_names=meta['class_names'],segmentation=[dict(comparison=r,metrics=m) for r,m in segmentation],
        feature_drift=features,ffm_factorial=factorial,per_image_evidence='per_image.jsonl',
        per_image_evidence_sha256=sha256(out/'per_image.jsonl')))
    f_index={(r['profile'],r['condition'],r['severity'],r['reference'],r['stage'],r['position'],r['stream']):r for r in features}
    def l2(profile,c,s,ref,stage,pos,stream):
        value=f_index[profile,c,s,ref,stage,pos,stream]['relative_l2']
        return 'null' if value is None else f'{value:.6f}'
    lines=[f"冻结B1五项诊断；MFNet val；样本{acc.sample_count}；预览={bool(identity['limit'])}",
        'FP32、原分辨率、单尺度不翻转；参数更新0、BN更新0。',
        f"FRM：S1/2单向切坏→好，FFM保留。FFM四格：Stage{identity['ffm_stages']}，Cross清零位置={identity['cross_zero_target']}。",
        'FFM与FRM切断分开测，不叠加；残差投影及归一化保留，两格均关闭不等于完全去除跨模态融合。',
        '原Clean先复现，结束逐项核对五种native矩阵；健康流relL2逐图等权，双Clean参照，零范数单列有效计数。',
        '','Clean参照 / mIoU9(%) / 相对native(pp)']
    for profile in CLEAN_PROFILES:
        r=index[profile,'clean',0];lines.append(f"{profile} / {r['mIoU9_percent']:.4f} / {r['clean_delta_vs_native_pp']:+.4f}")
    lines+=['','FRM：条件 / 等级 / 健康流 / native / cut_s12 / 增益pp / Clean变化pp / 扣Clean后的相对变化pp']
    for c,s,_,healthy in CASES:
        r=index['cut_s12_'+healthy,c,s];native=index['native',c,s]
        lines.append(f"{c} / {s} / {healthy} / {native['mIoU9_percent']:.4f} / {r['mIoU9_percent']:.4f} / {r['delta_vs_native_pp']:+.4f} / {r['clean_delta_vs_native_pp']:+.4f} / {r['clean_adjusted_rebound_pp']:+.4f}")
    lines+=['','健康流relL2：条件 / 等级 / profile / 参照 / S1前,后 / S2前,后 / S3前,后 / S4前,后']
    for c,s,_,healthy in CASES:
        for profile in ('native','cut_s12_'+healthy):
            for ref in ('native_clean','matched_clean'):
                values=[','.join(l2(profile,c,s,ref,stage,pos,healthy) for pos in ('pre','post')) for stage in range(1,5)]
                lines.append(f'{c} / {s} / {profile} / {ref} / '+' / '.join(values))
    lines+=['','FFM四格：条件 / 等级 / CP开CE开 / CP关CE开 / CP开CE关 / CP关CE关 / 三种相对native增益pp / 交互pp']
    for row in factorial:
        values=' / '.join(f'{row[k]:.4f}' for k in ('cp1_ce1','cp0_ce1','cp1_ce0','cp0_ce0'))
        deltas=','.join(f'{row[k]:+.4f}' for k in ('cp0_ce1_delta_pp','cp1_ce0_delta_pp','cp0_ce0_delta_pp'))
        lines.append(f"{row['condition']} / {row['severity']} / {values} / {deltas} / {row['interaction_pp']:+.4f}")
    lines+=['','relL2下降不等于分割提分；扣Clean差分与四格交互仅作描述性对照。',
        '完整逐类IoU/修对损害/矩阵见CSV和JSON；FFM不向下一编码stage反馈，不将其编码漂移视为独立收益。',
        f'耗时{seconds:.1f}秒；COMPLETE']
    (out/'source_summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines[:5]),flush=True);print('完整结果：'+str(out/'source_summary.txt'),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('data','checkpoint','baseline-report','output'):p.add_argument('--'+name,required=True)
    p.add_argument('--device',default='cuda:0');p.add_argument('--limit',type=int,default=0)
    p.add_argument('--ffm-stages',nargs='+',type=int,choices=[1,2,3,4],default=[1,2])
    p.add_argument('--cross-zero-target',choices=['residual','attention'],default='residual')
    p.add_argument('--resume',action='store_true');p.add_argument('--verify-data',action='store_true')
    args=p.parse_args()
    if args.limit<0 or len(set(args.ffm_stages))!=len(args.ffm_stages):p.error('limit非法或阶段重复')
    stages=sorted(args.ffm_stages);meta=manifest(args.data);protocol=read_json(ROOT/'protocols/robust_v1.json')
    if meta['dataset']!='mfnet' or len(meta['class_names'])!=9 or len(meta['splits']['val'])!=392:
        raise ValueError('仅接受既定MFNet val392；不读取test')
    names=meta['splits']['val'][:args.limit or None]
    raw=torch.load(args.checkpoint,map_location='cpu',weights_only=True);run=raw.get('run',{})
    if run.get('arm')!='B1' or run.get('benchmark_only') is not False:
        raise ValueError('必须是已完成正式B1训练的检查点，不接受B0/M1或测速权重')
    del raw
    snapshot=read_json(ROOT/'vendor/cmx_snapshot.json')
    for name,expected in snapshot['files'].items():
        if sha256(ROOT/'vendor/cmx'/name)!=expected:raise ValueError('vendor已改变：'+name)
    if args.verify_data:verify_files(args.data,meta,['val'])
    identity=dict(protocol='b1_frozen_frm_ffm_five_v1',checkpoint_sha256=sha256(args.checkpoint),
        checkpoint_arm='B1',manifest_sha256=meta['manifest_sha256'],protocol_sha256=digest(protocol),
        code_sha256=code_identity(),diagnostic_script_sha256=sha256(__file__),baseline_report_sha256=sha256(args.baseline_report),
        split='val',limit=args.limit,cases=[list(c) for c in CASES],ffm_stages=stages,cross_zero_target=args.cross_zero_target,
        ffm_zero_definition={'cross_residual':'end_proj1/end_proj2 outputs zero; original norms kept',
            'cross_attention':'cross_attn paired outputs zero; self projections and norms kept',
            'channel':'channel_emb.channel_embed branch output zero; residual projection and outer norm kept'},
        clean_profiles=list(CLEAN_PROFILES),forwards_per_image=31,precision='fp32',torch=str(torch.__version__),
        device_type=torch.device(args.device).type,inference={'scales':[1.0],'horizontal_flip':False,'resolution':'native','TF32':False},
        feature_references=['native_clean','matched_clean'],feature_metric='per-image flattened relative Frobenius L2; equal-image mean')
    expected=baseline_expectations(args.baseline_report,identity,names,bool(args.limit))
    for c,s,_,_ in CASES:
        if (c,s) not in expected:raise ValueError('基准报告缺少指定五项：'+c)
    out=Path(args.output)
    if out.exists() and any(out.iterdir()):
        if not args.resume or not (out/'identity.json').exists() or read_json(out/'identity.json')!=identity:
            raise ValueError('输出目录非空/身份不同；仅相同身份可--resume')
    out.mkdir(parents=True,exist_ok=True);write_json(out/'identity.json',identity)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True,warn_only=True);torch.manual_seed(protocol['seed'])
    model=build_model(9);load_segmentation(model,args.checkpoint);model.to(args.device).eval()
    before=model_state_sha(model);hooks_before=hook_identity(model);bn_before=bn_counters(model)
    acc=Accumulator();began=time.perf_counter();preflight=None
    try:
        preflight=clean_preflight(model,args.data,names,protocol,args.device)
        if not np.array_equal(preflight,expected['clean',0]):raise ValueError('B1 Clean矩阵未复现，停止干预')
        print(f"B1 Clean逐项复现：{100*score(preflight)['mIoU']:.4f}%",flush=True)
        journal=out/'per_image.jsonl';start=resume_images(journal,names,acc) if args.resume else 0
        print(f'五受损项，每图31次前向+Clean预检；已恢复{start}/{len(names)}张',flush=True)
        with journal.open('a',encoding='utf-8',newline='\n') as f:
            for index,name in enumerate(names[start:],start):
                rgb,thermal,gt=load_pair(args.data,name)
                image=evaluate_image(model,rgb,thermal,gt,protocol,name,args.device,stages,args.cross_zero_target)
                append_image(f,image);acc.add(image)
                print(f'[B1五项诊断] {index+1}/{len(names)} {name} elapsed={time.perf_counter()-began:.1f}s',flush=True)
        if acc.sample_count!=len(names):raise ValueError('样本数不完整')
        for c,s in [('clean',0)]+[(c,s) for c,s,_,_ in CASES]:
            if not np.array_equal(acc.find('native',c,s)['hist'],expected[c,s]):raise ValueError(f'native矩阵与B1基准不同：{c}/{s}')
    except BaseException as exc:
        write_json(out/'state_audit.json',dict(status='failed',before=before,after=model_state_sha(model),
            parameter_updates=0,BN_updates=0,hooks_restored=hook_identity(model)==hooks_before,error=str(exc)))
        raise
    after=model_state_sha(model)
    audit=dict(status='passed',before=before,after=after,parameter_updates=0,BN_updates=0,
        BN_counters_unchanged=bn_counters(model)==bn_before,hooks_restored=hook_identity(model)==hooks_before,
        all_modules_eval=not any(m.training for m in model.modules()),baseline_native_matrices_matched=6)
    if before!=after or not all(audit[k] for k in ('BN_counters_unchanged','hooks_restored','all_modules_eval')):
        audit['status']='failed';write_json(out/'state_audit.json',audit);raise RuntimeError('只读审计失败')
    write_json(out/'state_audit.json',audit)
    write_report(out,acc,meta,identity,preflight,audit,time.perf_counter()-began)
    print('COMPLETE',flush=True)


if __name__=='__main__':main()
