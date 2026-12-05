"""MFNet val only: standalone correctness pairing, Arm2 best/last vs Moddrop val18."""
import argparse
import json
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'tools')]
import numpy as np
import torch
from rgbt.common import manifest,read_json,digest,sha256,write_json
from rgbt.data import load_pair,verify_files
from rgbt.model import build_model
from rgbt.runtime import model_state_sha
from rgbt.robustness import normalize,corrupt,confusion,score,condition_list
from rgbt.standalone import inference_setup
from standalone_oof import load_reference,checked_teacher,write_csv


def setup(args):
    meta=manifest(args.data)
    if meta['dataset']!='mfnet' or len(meta['class_names'])!=9 or args.limit<0:raise ValueError('MFNet val only')
    names=meta['splits']['val'][:args.limit or None]
    if not args.limit and len(names)!=392:raise ValueError('formal evaluation requires val392')
    if set(names)&set(meta['splits']['train']):raise ValueError('train/val overlap')
    if any(not x.endswith(('D','N')) for x in names):raise ValueError('MFNet D/N filename convention required')
    # Never use test lists or test images to infer val day/night groups.
    verify_files(args.data,dict(meta,splits={'val':names}),['val'])
    inference_setup();protocol=read_json(ROOT/'protocols/robust_v1.json')
    out=Path(args.output)
    identity={'task':args.task,'manifest_sha256':meta['manifest_sha256'],'protocol_sha256':digest(protocol),
              'limit':args.limit,'script_sha256':sha256(__file__),'precision':'fp32','TF32':False,
              'device':args.device,'torch':str(torch.__version__),'split':'val','scales':[1.],'flip':False}
    return meta,names,protocol,out,identity


def frozen(model,device):
    model.to(device).eval()
    for p in model.parameters():p.requires_grad_(False)
    return model


def paired_counts(gt,pr,pt):
    valid=(gt>=0)&(gt<9);cr=pr==gt;ct=pt==gt
    # 0 both correct; 1 RGB only; 2 Thermal only; 3 both wrong
    q=np.where(cr,np.where(ct,0,1),np.where(ct,2,3))
    counts=np.bincount((q[valid]*9+gt[valid]).astype(np.int64),minlength=36).reshape(4,9)
    return counts,q,valid


def check_unchanged(models,before):
    audit={}
    for name,model in models.items():
        after=model_state_sha(model)
        if after!=before[name] or any(m.training for m in model.modules()) or any(p.requires_grad for p in model.parameters()):
            raise RuntimeError('read-only state/mode changed: '+name)
        audit[name]={'before':before[name],'after':after,'parameter_updates':0,'BN_updates':0}
    return audit


def rows_for(model,condition,severity,group,hist,meta):
    m=score(hist)
    return {'model':model,'condition':condition,'severity':severity,'group':group,'mIoU9_percent':100*m['mIoU'],
            **{f'IoU_{i}_{name}_percent':100*m['IoU_per_class'][i] for i,name in enumerate(meta['class_names'])}}


@torch.inference_mode()
def pair(args):
    meta,names,protocol,out,ident=setup(args)
    paths={'Standalone_RGB':Path(args.campaign_root)/'models/full/rgb/best_clean_val.pth',
           'Standalone_Thermal':Path(args.campaign_root)/'models/full/thermal/best_clean_val.pth',
           'B1_moddrop':Path(args.moddrop_checkpoint)}
    ident['checkpoints']={k:sha256(p) for k,p in paths.items()}
    if out.exists() and any(out.iterdir()):raise ValueError('output nonempty; choose a fresh directory')
    models={}
    for key,mod in [('Standalone_RGB','rgb'),('Standalone_Thermal','thermal')]:
        m,run,ep=load_reference(paths[key],meta,modality=mod)
        raw=torch.load(paths[key],map_location='cpu',weights_only=True)
        if 'val_mIoU9' not in raw:raise ValueError('full reference must be best_clean_val checkpoint')
        del raw;models[key]=frozen(m,args.device)
    raw=checked_teacher(paths['B1_moddrop'],'B1_moddrop',meta,protocol)
    model=build_model(9);model.load_state_dict(raw['model'],strict=True);del raw
    models['B1_moddrop']=frozen(model,args.device)
    before={k:model_state_sha(m) for k,m in models.items()}
    pairs={g:np.zeros((4,9),np.int64) for g in ['overall','day','night']}
    histories={k:{g:np.zeros((9,9),np.int64) for g in pairs} for k in ['Standalone_RGB','Standalone_Thermal','Moddrop_clean','Moddrop_rgb_only','Moddrop_thermal_only']}
    conditional={key:{g:np.zeros((4,9),np.int64) for g in pairs} for key in ['Moddrop_clean','Moddrop_rgb_only','Moddrop_thermal_only']}
    started=time.perf_counter()
    for n,item in enumerate(names,1):
        rgb,t,gt=load_pair(args.data,item);a=torch.from_numpy(normalize(rgb,protocol)[None]).to(args.device);b=torch.from_numpy(normalize(t,protocol)[None]).to(args.device)
        def pred(z):
            if not torch.isfinite(z).all():raise FloatingPointError('nonfinite logits: '+item)
            return z.argmax(1)[0].cpu().numpy()
        pr=pred(models['Standalone_RGB'](a));pt=pred(models['Standalone_Thermal'](b))
        predictions={'Standalone_RGB':pr,'Standalone_Thermal':pt,
                     'Moddrop_clean':pred(model(a,b)),'Moddrop_rgb_only':pred(model(a,torch.zeros_like(b))),
                     'Moddrop_thermal_only':pred(model(torch.zeros_like(a),b))}
        counts,q,valid=paired_counts(gt,pr,pt)
        for group in ['overall','day' if item.endswith('D') else 'night']:
            pairs[group]+=counts
            for key,p in predictions.items():
                histories[key][group]+=confusion(gt,p,9)
                if key in conditional:
                    ok=valid&(p==gt)
                    conditional[key][group]+=np.bincount((q[ok]*9+gt[ok]).astype(np.int64),minlength=36).reshape(4,9)
        if n==1 or n%50==0 or n==len(names):print(f'paired val: {n}/{len(names)}',flush=True)
    audit=check_unchanged(models,before);rows=[];metric_rows=[]
    for group,array in pairs.items():
        for c,name in [(-1,'foreground_all')]+list(enumerate(meta['class_names'])):
            v=array[:,1:].sum(1) if c==-1 else array[:,c];denom=int(v.sum())
            row={'group':group,'class':name,'GT_pixels':denom}
            for i,key in enumerate(['both_correct','rgb_only_correct','thermal_only_correct','both_wrong']):
                row[key+'_pixels']=int(v[i]);row[key+'_percent']=100*int(v[i])/denom if denom else None
                # Conditional Moddrop correctness within each quadrant, with explicit denominators.
                for label,groups in conditional.items():
                    numer=int(groups[group][i,1:].sum() if c==-1 else groups[group][i,c])
                    row[label+'_'+key+'_correct_pixels']=numer
            rows.append(row)
    for key,groups in histories.items():
        for group,h in groups.items():metric_rows.append(rows_for(key,'clean' if key.startswith('Standalone') else key.removeprefix('Moddrop_'),0,group,h,meta))
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'pairing.csv',rows);write_csv(out/'metrics.csv',metric_rows);write_json(out/'state_audit.json',audit)
    write_json(out/'source_report.json',{'identity':ident,'preview_only':bool(args.limit),'sample_count':len(names),'group_sample_counts':{'overall':len(names),'day':sum(x.endswith('D') for x in names),'night':sum(x.endswith('N') for x in names)},
        'quadrant_order':['both_correct','rgb_only_correct','thermal_only_correct','both_wrong'],
        'GT_counts_and_pairing':rows,'confusions':{k:{g:h.tolist() for g,h in v.items()} for k,v in histories.items()},
        'metrics':metric_rows,'state_audit':audit,'elapsed_seconds':time.perf_counter()-started})
    lines=['全量单模态正确性配对；MFNet val；FP32原图SS无翻转；参数/BN更新0；预览='+str(bool(args.limit)),
           '比例分母=对应GT前景/类别像素；四格互斥且和为100%；不等于IoU。',
           '分组 / 类别 / GT像素 / 都对 / 仅RGB对 / 仅Thermal对 / 都错 (%)']
    for r in rows:
        def fmt(v):return f'{v:.4f}' if v is not None else 'NA'
        lines.append(' / '.join([r['group'],r['class'],str(r['GT_pixels'])]+[fmt(r[k+'_percent']) for k in ['both_correct','rgb_only_correct','thermal_only_correct','both_wrong']]))
    lines+=['模型 / 分组 / mIoU9(%)']
    for r in metric_rows:lines.append(f"{r['model']} / {r['group']} / {r['mIoU9_percent']:.4f}")
    lines+=['逐类IoU和三种Moddrop输入的对照见metrics.csv；各四格内融合正确数见pairing.csv。','COMPLETE']
    (out/'source_summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8');print('\n'.join(lines),flush=True)


@torch.inference_mode()
def val18(args):
    meta,names,protocol,out,ident=setup(args)
    paths={'B1_moddrop_best':Path(args.moddrop_checkpoint),'Arm2_best':Path(args.arm2_root)/'best_clean_val.pth','Arm2_last500':Path(args.arm2_root)/'last_ep500.pth'}
    ident['checkpoints']={k:sha256(p) for k,p in paths.items()}
    conditions=condition_list(protocol)
    if len(conditions)!=18:raise ValueError('requires original val18')
    path=out/'source_report.json'
    if path.exists():
        report=read_json(path)
        if not args.resume or report['identity']!=ident:raise ValueError('nonempty/different identity; same identity --resume only')
    else:
        if out.exists() and any(out.iterdir()):raise ValueError('output nonempty')
        report={'identity':ident,'preview_only':bool(args.limit),'models':{},'status':'running'}
    out.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
    for label,checkpoint in paths.items():
        raw=torch.load(checkpoint,map_location='cpu',weights_only=True);run=raw['run']
        if label.startswith('B1'):
            checked_teacher(checkpoint,'B1_moddrop',meta,protocol)
        else:
            if run.get('arm')!='Arm2_H0_KD' or run.get('benchmark_only') is not False or run.get('manifest_sha256')!=meta['manifest_sha256'] or run.get('protocol_sha256')!=digest(protocol):raise ValueError('not formal Arm2 matching dataset/protocol')
            if label=='Arm2_last500' and raw['epoch']!=500:raise ValueError('not epoch500')
            if label=='Arm2_best' and 'val_mIoU9' not in raw:raise ValueError('not best clean val')
            if run.get('baseline_checkpoint_sha256')!=ident['checkpoints']['B1_moddrop_best']:raise ValueError('different Moddrop reference')
        model=build_model(9);model.load_state_dict(raw['model'],strict=True);del raw
        frozen(model,args.device);before=model_state_sha(model)
        results=report['models'].setdefault(label,{'conditions':[]})
        for condition,severity in conditions:
            if any((v['condition'],v['severity'])==(condition,severity) for v in results['conditions']):continue
            groups={g:np.zeros((9,9),np.int64) for g in ['overall','day','night']}
            for n,item in enumerate(names,1):
                rgb,t,gt=load_pair(args.data,item);a,b=corrupt(rgb,t,protocol,'mfnet',item,condition,severity)
                z=model(torch.from_numpy(a[None]).to(args.device),torch.from_numpy(b[None]).to(args.device))
                if not torch.isfinite(z).all():raise FloatingPointError('nonfinite logits')
                h=confusion(gt,z.argmax(1)[0].cpu().numpy(),9)
                for g in ['overall','day' if item.endswith('D') else 'night']:groups[g]+=h
            results['conditions'].append({'condition':condition,'severity':severity,'groups':{g:score(h) for g,h in groups.items()}})
            write_json(path,report)
            print(f"{label} {condition}/{severity}: {100*score(groups['overall'])['mIoU']:.4f}%",flush=True)
        results['state_audit']=check_unchanged({label:model},{label:before})[label];del model
        write_json(path,report)
    rows=[];aggregate={};compare=[]
    for label,v in report['models'].items():
        aggregate[label]={}
        for group in ['overall','day','night']:
            cond={(r['condition'],r['severity']):r['groups'][group] for r in v['conditions']}
            a={'Clean':cond['clean',0]['mIoU'],'RGB_only':cond['rgb_only',0]['mIoU'],'Thermal_only':cond['thermal_only',0]['mIoU']}
            a['Missing_only_mean']=(a['RGB_only']+a['Thermal_only'])/2
            a['Degraded15_mean']=sum(x['mIoU'] for (c,s),x in cond.items() if s>0)/15
            aggregate[label][group]=a
        for r in v['conditions']:
            for group,m in r['groups'].items():rows.append(rows_for(label,r['condition'],r['severity'],group,np.array(m['confusion_matrix']),meta))
    for group in ['overall','day','night']:
        for metric in ['Clean','RGB_only','Thermal_only','Missing_only_mean','Degraded15_mean']:
            base=aggregate['B1_moddrop_best'][group][metric]
            compare.append({'group':group,'metric':metric,'B1_moddrop_percent':100*base,
                'Arm2_best_percent':100*aggregate['Arm2_best'][group][metric],
                'Arm2_best_gain_pp':100*(aggregate['Arm2_best'][group][metric]-base),
                'Arm2_last500_percent':100*aggregate['Arm2_last500'][group][metric],
                'Arm2_last500_gain_pp':100*(aggregate['Arm2_last500'][group][metric]-base)})
    write_csv(out/'metrics.csv',rows);write_csv(out/'comparison.csv',compare)
    # Explicit side-by-side per-class table, rather than forcing manual row matching.
    indexed={(r['model'],r['condition'],r['severity'],r['group']):r for r in rows};class_compare=[]
    for condition,severity in conditions:
        for group in ['overall','day','night']:
            for i,name in enumerate(meta['class_names']):
                key=f'IoU_{i}_{name}_percent'
                base=indexed['B1_moddrop_best',condition,severity,group][key]
                best=indexed['Arm2_best',condition,severity,group][key];last=indexed['Arm2_last500',condition,severity,group][key]
                class_compare.append({'condition':condition,'severity':severity,'group':group,'class':name,
                    'B1_moddrop_IoU_percent':base,'Arm2_best_IoU_percent':best,'best_gain_pp':best-base,
                    'Arm2_last500_IoU_percent':last,'last500_gain_pp':last-base})
    write_csv(out/'per_class_comparison.csv',class_compare)
    write_json(out/'state_audit.json',{k:v['state_audit'] for k,v in report['models'].items()})
    report.update(aggregates=aggregate,status='complete',group_sample_counts={'overall':len(names),'day':sum(x.endswith('D') for x in names),'night':sum(x.endswith('N') for x in names)},elapsed_seconds=time.perf_counter()-started);write_json(path,report)
    lines=[f'Arm2 H0 vs B1_moddrop；MFNet val{len(names)}；FP32/原图SS无翻转；预览='+str(bool(args.limit)),
           '仅18项开发退化；无test/封存评测；缺失=归一化输入置零；参数/BN更新0。',
           '分组 / 指标 / Moddrop / Arm2 best / 差pp / Arm2 last500 / 差pp']
    for r in compare:lines.append(f"{r['group']} / {r['metric']} / {r['B1_moddrop_percent']:.4f} / {r['Arm2_best_percent']:.4f} / {r['Arm2_best_gain_pp']:+.4f} / {r['Arm2_last500_percent']:.4f} / {r['Arm2_last500_gain_pp']:+.4f}")
    lines+=['全部条件×昼夜×逐类IoU见metrics.csv；矩阵见source_report.json；COMPLETE']
    (out/'source_summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8');print('\n'.join(lines),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='task',required=True)
    for name in ['pair','val18']:
        q=sub.add_parser(name);q.add_argument('--data',required=True);q.add_argument('--moddrop-checkpoint',required=True);q.add_argument('--output',required=True)
        q.add_argument('--device',default='cuda:0');q.add_argument('--limit',type=int,default=0)
        if name=='pair':q.add_argument('--campaign-root',required=True)
        else:q.add_argument('--arm2-root',required=True);q.add_argument('--resume',action='store_true')
    args=p.parse_args();(pair if args.task=='pair' else val18)(args)

if __name__=='__main__':main()
