"""MFNet official-source-style SS/MS+Flip evaluation. Test maxima are test-selected."""
import argparse
import csv
import json
import re
import time
from pathlib import Path
import numpy as np
import torch
from rgbt.common import manifest,read_json,write_json,sha256,digest
from rgbt.model import build_model
from rgbt.data import verify_files
from rgbt.robustness import confusion
from rgbt.runtime import model_state_sha
from rgbt.cmx_official import load_official_pair,OfficialPredictor,official_score,cv_module


def checkpoint_paths(path):
    p=Path(path)
    if p.is_file():return [p]
    if not p.is_dir():raise FileNotFoundError('checkpoint file/directory missing: '+str(p))
    found=[x for x in p.glob('epoch_*.pth') if re.fullmatch(r'epoch_\d+\.pth',x.name)]
    if not found:raise ValueError('no epoch_*.pth checkpoints found')
    return sorted(found,key=lambda x:int(x.stem.split('_')[-1]))


def load_checkpoint(model,path):
    raw=torch.load(path,map_location='cpu',weights_only=True)
    epoch=raw.get('epoch') if isinstance(raw,dict) else None
    state=raw.get('model',raw.get('state_dict',raw)) if isinstance(raw,dict) else raw
    if not isinstance(state,dict) or not state or not all(isinstance(v,torch.Tensor) for v in state.values()):raise ValueError('unsupported checkpoint format')
    state={k.removeprefix('module.'):v for k,v in state.items()}
    model.load_state_dict(state,strict=True)
    return int(epoch) if epoch is not None else None


def summaries(results,preview,class_names=None):
    rows=[];best={}
    names=class_names or [str(i) for i in range(9)]
    for r in results:
        row={'checkpoint':r['checkpoint'],'epoch':r['epoch'],'mode':r['mode']}
        for group,m in r['groups'].items():
            row[group+'_mIoU_percent']=100*m['mIoU'] if m['mIoU'] is not None else None
            row.update({f'{group}_IoU_{i}_{names[i]}_percent':100*v if v is not None else None for i,v in enumerate(m['IoU_per_class'])})
        rows.append(row)
    for mode in ['SS','MS_Flip']:
        candidates=[r for r in results if r['mode']==mode and r['groups']['overall']['mIoU'] is not None]
        winner=max(candidates,key=lambda x:x['groups']['overall']['mIoU']) if candidates else None
        best[mode]={'checkpoint':winner['checkpoint'],'epoch':winner['epoch'],'mIoU_percent':100*winner['groups']['overall']['mIoU']} if winner and not preview else None
    return rows,best


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True);p.add_argument('--checkpoint',required=True,help='single .pth or directory of epoch_*.pth')
    p.add_argument('--output',required=True);p.add_argument('--device',default='cuda:0')
    p.add_argument('--color-order',choices=['bgr','rgb'],default='bgr',help='bgr reproduces upstream imread flag; rgb is explicit diagnostic override')
    p.add_argument('--limit',type=int,default=0,help='preview only; no official highest checkpoint selected')
    p.add_argument('--resume',action='store_true');p.add_argument('--verify-data',action='store_true')
    args=p.parse_args();meta=manifest(args.data);cv=cv_module()
    if meta['dataset']!='mfnet' or len(meta['class_names'])!=9 or args.limit<0:raise ValueError('MFNet9 only')
    names=meta['splits']['test'][:args.limit or None]
    if not args.limit and len(names)!=393:raise ValueError('formal evaluation requires official test393')
    if set(names)&(set(meta['splits']['train'])|set(meta['splits']['val'])):raise ValueError('test overlaps train/val')
    if args.verify_data:verify_files(args.data,dict(meta,splits={'test':names}),['test'])
    paths=checkpoint_paths(args.checkpoint);protocol=read_json(Path(__file__).parent/'protocols/robust_v1.json')
    identity={'protocol':'cmx_mfnet_upstream_eval_v1','manifest_sha256':meta['manifest_sha256'],'normalization_mean_std':{k:protocol[k] for k in ['mean','std']},
              'checkpoints':{str(x.resolve()):sha256(x) for x in paths},'color_order':args.color_order,
              'limit':args.limit,'precision':'fp32','TF32':False,'torch':str(torch.__version__),'opencv':cv.__version__,
              'implementation_sha256':digest({f:sha256(Path(__file__).parent/f) for f in ['eval_cmx_official.py','rgbt/cmx_official.py']}),
              'crop_size':[480,640],'stride_rate':2/3,'split':'test','rectangular_window_indexing':'PUBLIC SOURCE H/W SWAP PRESERVED; MS>1 may contain negative crop starts; SS unaffected',
              'fusion':'upstream exp(original_logits + inverse_flip_logits), sum overlapping crop scores WITHOUT count division, cv2 resize scores and sum scales',
              'modes':{'SS':{'scales':[1.0],'flip':False},'MS_Flip':{'scales':[.75,1.,1.25],'flip':True}},
              'selection_notice':'highest overall mIoU checkpoint is selected ON TEST; not val-selected or an independent blind-test result'}
    out=Path(args.output);report_path=out/'official_eval_summary.json'
    if report_path.exists():
        report=read_json(report_path)
        if not args.resume or report['identity']!=identity:raise ValueError('output exists/different identity; same identity --resume only')
    else:
        if out.exists() and any(out.iterdir()):raise ValueError('nonempty output directory')
        report={'identity':identity,'preview_only':bool(args.limit),'class_names':meta['class_names'],'sample_count':len(names),'results':[],'status':'running'}
    out.mkdir(parents=True,exist_ok=True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    model=build_model(9).to(args.device).eval()
    for parameter in model.parameters():parameter.requires_grad_(False)
    started=time.perf_counter()
    for ck in paths:
        epoch=load_checkpoint(model,ck);before=model_state_sha(model)
        for mode,settings in identity['modes'].items():
            if any(r['checkpoint']==str(ck.resolve()) and r['mode']==mode for r in report['results']):continue
            groups={g:np.zeros((9,9),np.int64) for g in ['overall','day','night']};group_counts={g:0 for g in groups}
            predictor=OfficialPredictor(model,protocol,args.device)
            for n,item in enumerate(names,1):
                rgb,t,gt=load_official_pair(args.data,item,args.color_order)
                if gt.shape!=(480,640):raise ValueError('MFNet official native resolution must be 480x640')
                if not item.endswith(('D','N')):raise ValueError('MFNet D/N sample suffix required')
                prediction=predictor.predict(rgb,t,**settings);h=confusion(gt,prediction,9)
                for g in ['overall','day' if item.endswith('D') else 'night']:groups[g]+=h;group_counts[g]+=1
                if n==1 or n%50==0 or n==len(names):print(f'{ck.name} {mode}: {n}/{len(names)}',flush=True)
            after=model_state_sha(model)
            if before!=after:raise RuntimeError('evaluation changed model state')
            r={'checkpoint':str(ck.resolve()),'epoch':epoch,'mode':mode,'group_sample_counts':group_counts,
               'groups':{g:official_score(h) for g,h in groups.items()},'network_forwards':predictor.forwards,
               'state_audit':{'before':before,'after':after,'parameter_updates':0,'BN_updates':0}}
            report['results'].append(r)
            rows,best=summaries(report['results'],bool(args.limit),meta['class_names']);report['best_on_test']=best
            write_json(report_path,report)
            print(f"{ck.name} {mode} overall={100*r['groups']['overall']['mIoU']:.4f}%",flush=True)
    rows,best=summaries(report['results'],bool(args.limit),meta['class_names']);report.update(best_on_test=best,status='complete',elapsed_seconds=time.perf_counter()-started)
    write_json(report_path,report)
    with (out/'official_eval_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=[f'CMX公开源码风格评测；MFNet test{len(names)}；预览={bool(args.limit)}；输入={args.color_order.upper()}',
           'FP32/TF32关闭；SS原图；MS+Flip=.75/1/1.25、480x640滑窗、stride2/3、exp融合；零并集按官方nanmean。',
           '权重 / epoch / 模式 / Overall / Day / Night mIoU(%)']
    def fmt(v):return f'{100*v:.4f}' if v is not None else 'NA'
    for r in report['results']:lines.append(f"{Path(r['checkpoint']).name} / {r['epoch']} / {r['mode']} / "+' / '.join(fmt(r['groups'][g]['mIoU']) for g in ['overall','day','night']))
    lines+=['MS+Flip保留公开源码矩形滑窗高宽索引交换；不等于修正滑窗后的TTA，不能保证提分。','最高分由test扫描获得，不能表述为val选模后的盲测结果。',json.dumps(best,ensure_ascii=False),'COMPLETE']
    (out/'source_summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8');print('\n'.join(lines),flush=True)

if __name__=='__main__':main()
