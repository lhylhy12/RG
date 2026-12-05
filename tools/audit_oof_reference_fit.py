"""现有6个OOF单模态参照：inner_train/target零训练逐类核验，禁止读val/test/inner_cal图像。"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
from rgbt.common import manifest,read_json,digest,sha256
from rgbt.robustness import confusion,score
from rgbt.runtime import model_state_sha
from rgbt.standalone import load_plan,local_code_sha,inference_setup,predict_single
from standalone_oof import load_reference,sealed_read,sealed_write,write_csv


def metrics(hist):
    h=np.asarray(hist,np.int64);tp=np.diag(h);gt=h.sum(1);pred=h.sum(0)
    result=score(h)
    result.update(recall=[float(a/b) if b else None for a,b in zip(tp,gt)],
                  precision=[float(a/b) if b else None for a,b in zip(tp,pred)],
                  GT_pixels=gt.tolist(),predicted_pixels=pred.tolist(),TP=tp.tolist(),
                  FN=(gt-tp).tolist(),FP=(pred-tp).tolist())
    return result


def bn_counts(model):
    return {n:int(x) for n,x in model.named_buffers() if n.endswith('num_batches_tracked')}


def assert_frozen(model):
    if any(m.training for m in model.modules()) or any(p.requires_grad for p in model.parameters()):
        raise RuntimeError('必须全模型eval且参数冻结；禁止Dropout/BN训练态')


def cache_info(folder,checkpoint,meta,plan,k,modality):
    index=sealed_read(folder/'cache_index.json');temp=sealed_read(folder/'temperature.json');ident=index['identity']
    expected={'checkpoint_sha256':sha256(checkpoint),'manifest_sha256':meta['manifest_sha256'],
              'plan_sha256':plan['payload_sha256'],'fold':k,'modality':modality,'implementation_sha256':local_code_sha()}
    if any(ident.get(key)!=v for key,v in expected.items()):raise ValueError('r缓存与本次OOF权重/数据/计划身份不符')
    f=plan['folds'][str(k)]
    if index['training_ids']!=f['inner_train_ids'] or index['calibration_ids']!=f['inner_cal_ids'] or set(index['images'])!=set(f['target_ids']):
        raise ValueError('r缓存训练/校准/目标清单不符')
    if index['temperature_result_sha256']!=sha256(folder/'temperature.json') or temp['identity']!=ident:
        raise ValueError('r缓存温度谱系不符')
    if not temp.get('converged') or not np.isfinite(temp['temperature']) or temp['temperature']<=0 or index['temperature']!=temp['temperature']:
        raise ValueError('缓存温度无效')
    return index,temp['temperature']


@torch.inference_mode()
def evaluate_split(model,data,names,modality,protocol,device,meta,cache=None,folder=None,temperature=None,atol=1e-5):
    assert_frozen(model)
    hist=np.zeros((9,9),np.int64);images=np.zeros(9,np.int64);low=np.zeros(9,np.int64)
    max_error=0.;checked=0;valid_total=0
    for i,item in enumerate(names,1):
        for sub in [('RGB' if modality=='rgb' else 'Thermal'),'Label']:
            if sha256(Path(data)/sub/(item+'.png'))!=meta['samples'][item]['sha256'][sub]:raise ValueError('输入/GT SHA不符: '+item+'/'+sub)
        logits,gt=predict_single(model,data,item,modality,protocol,device)
        prediction=logits.argmax(0).cpu().numpy();valid=(gt>=0)&(gt<9)
        hist+=confusion(gt,prediction,9);images[np.unique(gt[valid])]+=1
        if cache is not None:
            entry=cache['images'][item];file=folder/entry['file']
            if sha256(file)!=entry['sha256'] or entry['label_sha256']!=meta['samples'][item]['sha256']['Label']:
                raise ValueError('r缓存或标签身份改变: '+item)
            with np.load(file) as z:r=np.array(z['r'])
            if r.shape!=gt.shape or r.dtype!=np.float32 or list(gt.shape)!=entry['shape']:
                raise ValueError('r形状或dtype不符: '+item)
            if not np.isfinite(r[valid]).all() or not np.isnan(r[~valid]).all() or (r[valid]<0).any() or (r[valid]>1).any():
                raise ValueError('r有效/ignore像素值非法')
            y=torch.from_numpy(np.where(valid,gt,0).astype(np.int64)).to(device)
            current=torch.softmax(logits/temperature,0).gather(0,y[None])[0].cpu().numpy()
            err=float(np.max(np.abs(current[valid]-r[valid]))) if valid.any() else 0.
            max_error=max(max_error,err)
            if err>atol:raise ValueError(f'r与当前原图预测不一致: {item}, max_abs_error={err}, tol={atol}')
            selected=valid&(r<.1)
            if np.any(selected&(prediction==gt)):
                raise RuntimeError('9类下rGT<0.1却预测正确，需检查缓存/类别/归一化')
            low+=np.bincount(gt[selected],minlength=9)
            checked+=1;valid_total+=int(valid.sum())
        if i==1 or i%50==0 or i==len(names):print(f'  {i}/{len(names)}',flush=True)
    result={'samples':len(names),'sample_ids_sha256':digest(names),'metrics':metrics(hist),
            'images_with_GT_per_class':images.tolist()}
    if cache is not None:
        result['cache_check']={'images':checked,'valid_pixels':valid_total,'max_abs_error':max_error,
                               'absolute_tolerance':atol,'low_r_counts_per_class':low.tolist(),
                               'all_low_r_pixels_are_prediction_errors':True,'temperature_reused':temperature,'temperature_refitted':False}
        if np.any(low>np.asarray(result['metrics']['FN'])):raise RuntimeError('低r计数超过预测错误计数')
    return result


def pct(x):return f'{100*x:.4f}' if x is not None else 'NA'


def tables(report,meta):
    names=meta['class_names'];per_class=[];summary=[]
    for key,unit in report['units'].items():
        train=unit['splits']['inner_train'];target=unit['splits']['target']
        for i,name in enumerate(names):
            a,b=train['metrics'],target['metrics'];rr=a['recall'][i];tr=b['recall'][i]
            row={'fold':unit['fold'],'modality':unit['modality'],'class_id':i,'class':name,
                 'train_GT_pixels':a['GT_pixels'][i],'target_GT_pixels':b['GT_pixels'][i],
                 'train_images_with_GT':train['images_with_GT_per_class'][i],
                 'target_images_with_GT':target['images_with_GT_per_class'][i],
                 'train_IoU_percent':100*a['IoU_per_class'][i],'target_IoU_percent':100*b['IoU_per_class'][i],
                 'train_recall_percent':100*rr if rr is not None else None,'target_recall_percent':100*tr if tr is not None else None,
                 'target_minus_train_recall_pp':100*(tr-rr) if rr is not None and tr is not None else None,
                 'train_precision_percent':100*a['precision'][i] if a['precision'][i] is not None else None,
                 'target_precision_percent':100*b['precision'][i] if b['precision'][i] is not None else None,
                 'target_predicted_pixels':b['predicted_pixels'][i],'target_TP':b['TP'][i],'target_FN':b['FN'][i],
                 'target_FP':b['FP'][i]}
            if target.get('cache_check'):row['target_low_r_pixels']=target['cache_check']['low_r_counts_per_class'][i]
            per_class.append(row)
        summary.append({'fold':unit['fold'],'modality':unit['modality'],'inner_train_samples':train['samples'],'target_samples':target['samples'],
                        'train_mIoU9_percent':100*train['metrics']['mIoU'],'target_mIoU9_percent':100*target['metrics']['mIoU']})
    pooled={}
    for modality in ['rgb','thermal']:
        units=[u for u in report['units'].values() if u['modality']==modality]
        hist=np.sum([np.asarray(u['splits']['target']['metrics']['confusion_matrix'],np.int64) for u in units],axis=0)
        pooled[modality]={'samples':sum(u['splits']['target']['samples'] for u in units),'metrics':metrics(hist),
                          'note':'target folds disjoint, pooled confusion; inner_train is NOT pooled because images overlap across models'}
    return per_class,summary,pooled


def check_previous_events(path,units,pooled,preview):
    if not path.exists() or preview:return {'checked':False,'reason':'event CSV absent or preview'}
    with path.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    names=['unlabeled','car','person','bike','curve','car_stop','guardrail','color_cone','bump']
    checks=0
    for r in rows:
        if r['class'] not in names:continue
        c=names.index(r['class']);mod=r['reference_modality']
        if r['scene']=='overall':
            measure=pooled[mod]['metrics'];low=np.sum([np.array(u['splits']['target']['cache_check']['low_r_counts_per_class']) for u in units.values() if u['modality']==mod],axis=0)
        elif r['scene'] in ['fold0','fold1','fold2']:
            target=units[r['scene'][-1]+'/'+mod]['splits']['target'];measure=target['metrics'];low=target['cache_check']['low_r_counts_per_class']
        else:continue
        if int(r['GT_pixels'])!=measure['GT_pixels'][c] or int(r['event_pixels'])>low[c] or int(r['event_pixels'])>measure['FN'][c]:
            raise ValueError('历史教师事件与本次OOF预测错误计数矛盾: '+str(r))
        checks+=1
    return {'checked':True,'checked_class_rows':checks,'rule':'teacher event count <= total low-r count <= reference FN; GT denominators identical'}


def finalize(out,report,meta,event_path):
    classes,summary,pooled=tables(report,meta)
    consistency=check_previous_events(event_path,report['units'],pooled,report['preview_only'])
    write_csv(out/'per_class.csv',classes);write_csv(out/'model_summary.csv',summary)
    report.update(pooled_target=pooled,event_consistency=consistency,status='complete')
    sealed_write(out/'source_report.json',report)
    sealed_write(out/'state_audit.json',{k:u['state_audit'] for k,u in report['units'].items()})
    lines=[f"OOF单模态参照零训练核验；预览={report['preview_only']}",
           'FP32/原分辨率/单尺度无翻转；eval，Dropout关闭，参数和BN更新0。',
           '只读各模型inner_train与其未见target；不读inner_cal/外部val/test图像，不重新拟合温度。',
           '原始混淆矩阵行=GT、列=预测；IoU零并集计0，Recall无GT记NA。',
           '汇总OOF只合并互斥target矩阵；不合并有重叠图像的inner_train作为独立训练集分数。',
           '模态 / target样本 / 合并OOF mIoU9(%) / 护栏Recall(%) / 减速带Recall(%)']
    for mod,v in pooled.items():
        lines.append(f"{mod} / {v['samples']} / {pct(v['metrics']['mIoU'])} / {pct(v['metrics']['recall'][6])} / {pct(v['metrics']['recall'][8])}")
    lines+=['','外折 / 模态 / 类别 / train GT像素(图数) / target GT像素(图数) / train IoU / target IoU / train Recall / target Recall / Recall差pp']
    for r in classes:
        def fmt(v):return f'{v:.4f}' if v is not None else 'NA'
        lines.append(f"{r['fold']} / {r['modality']} / {r['class']} / {r['train_GT_pixels']}({r['train_images_with_GT']}) / {r['target_GT_pixels']}({r['target_images_with_GT']}) / {r['train_IoU_percent']:.4f} / {r['target_IoU_percent']:.4f} / {fmt(r['train_recall_percent'])} / {fmt(r['target_recall_percent'])} / {fmt(r['target_minus_train_recall_pp'])}")
    lines+=['','现有r缓存：全部target逐像素与本次softmax(z/T)[GT]核对；T复用，不重新拟合。',
            '训练内高/目标低支持泛化差距；两边都低支持训练内未充分识别。只描述当前模型，不作模态不可学证明。',
            '详细9×9矩阵、TP/FN/FP、预测像素数及state SHA见source_report.json。',
            f"耗时{report['elapsed_seconds']:.1f}秒；COMPLETE"]
    (out/'source_summary.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True);p.add_argument('--split-plan',required=True)
    p.add_argument('--campaign-root',required=True);p.add_argument('--output',required=True)
    p.add_argument('--device',default='cuda:0');p.add_argument('--limit',type=int,default=0,help='各split取前N图，仅作preview')
    p.add_argument('--resume',action='store_true');args=p.parse_args()
    if args.limit<0:raise ValueError('limit必须非负')
    meta=manifest(args.data);plan=load_plan(args.split_plan,meta);protocol=read_json(ROOT/'protocols/robust_v1.json')
    if meta['dataset']!='mfnet' or len(meta['class_names'])!=9:raise ValueError('仅支持MFNet9类')
    if not args.limit and len(meta['splits']['train'])!=784:raise ValueError('正式核验必须train784')
    campaign=Path(args.campaign_root);paths={};cache_identity={}
    for k in range(3):
        for mod in ['rgb','thermal']:
            key=f'{k}/{mod}';ck=campaign/'models'/f'fold{k}'/mod/'last_ep500.pth';folder=campaign/'oof'/f'fold{k}'/mod
            paths[key]=ck
            cache,_=cache_info(folder,ck,meta,plan,k,mod)
            cache_identity[key]={'checkpoint_sha256':sha256(ck),'cache_index_sha256':sha256(folder/'cache_index.json'),'temperature_sha256':sha256(folder/'temperature.json')}
    event_path=campaign/'teacher_audit/event_rates.csv'
    identity={'protocol':'mfnet_oof_reference_fit_audit_v1','manifest_sha256':meta['manifest_sha256'],
              'plan_sha256':plan['payload_sha256'],'reference_code_sha256':local_code_sha(),'script_sha256':sha256(__file__),
              'protocol_sha256':digest(protocol),'models':cache_identity,'limit':args.limit,'device':args.device,
              'torch':str(torch.__version__),'cuda':torch.version.cuda,'precision':'fp32','TF32':False,
              'event_csv_sha256':sha256(event_path) if event_path.exists() else None,'cache_max_abs_tolerance':1e-5}
    out=Path(args.output)
    if (out/'source_report.json').exists():
        report=sealed_read(out/'source_report.json')
        if not args.resume or report['identity']!=identity:raise ValueError('输出存在或身份不符；只允许同身份--resume')
    else:
        if out.exists() and any(out.iterdir()):raise ValueError('输出非空且缺少有效身份')
        report={'identity':identity,'preview_only':bool(args.limit),'status':'running','units':{},'elapsed_seconds':0.}
    out.mkdir(parents=True,exist_ok=True);inference_setup();started=time.perf_counter()
    for k in range(3):
        for mod in ['rgb','thermal']:
            key=f'{k}/{mod}';unit=report['units'].get(key)
            if unit and set(unit['splits'])=={'inner_train','target'} and unit.get('state_audit'):
                print('REUSED',key,flush=True);continue
            ck=paths[key];model,run,epoch=load_reference(ck,meta,plan,k,mod,True)
            model.to(args.device).eval()
            for parameter in model.parameters():parameter.requires_grad_(False)
            before=model_state_sha(model);counters=bn_counts(model);assert_frozen(model)
            folder=campaign/'oof'/f'fold{k}'/mod;cache,T=cache_info(folder,ck,meta,plan,k,mod)
            unit=unit or {'fold':k,'modality':mod,'epoch':epoch,'splits':{}}
            for split in ['inner_train','target']:
                if split in unit['splits']:continue
                names=plan['folds'][str(k)][split+'_ids'][:args.limit or None]
                if not set(names)<=set(meta['splits']['train']):raise ValueError('核验读取超出train')
                print(f'fold={k} modality={mod} split={split} samples={len(names)}',flush=True)
                unit['splits'][split]=evaluate_split(model,args.data,names,mod,protocol,args.device,meta,
                    cache=cache if split=='target' else None,folder=folder,temperature=T)
                assert_frozen(model)
                if model_state_sha(model)!=before or bn_counts(model)!=counters:raise RuntimeError('只读核验改变参数/BN状态')
                report['units'][key]=unit;sealed_write(out/'source_report.json',report)
            unit['state_audit']={'before':before,'after':model_state_sha(model),'parameter_updates':0,'BN_updates':0,
                                 'BN_counters_unchanged':bn_counts(model)==counters,'all_eval_and_frozen':True}
            report['units'][key]=unit;sealed_write(out/'source_report.json',report);del model
    report['elapsed_seconds']+=time.perf_counter()-started
    finalize(out,report,meta,event_path)


if __name__=='__main__':main()
