"""仅用MFNet train，按连续编号代理块/真实scene-map建立固定嵌套OOF计划。"""
import argparse
import re
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from PIL import Image
from rgbt.common import manifest,read_json,write_json,digest,sha256
from rgbt.standalone import train_content_identity,load_plan


def feature(block):
    return np.asarray([block['day_count'],block['night_count'],*block['histogram'][1:],len(block['ids'])],float)


def assign_blocks(blocks, seed):
    vectors=np.stack([feature(b) for b in blocks]);total=vectors.sum(0);scale=np.maximum(total,1)
    weight=np.array([2,2,*([1]*8),3])
    edges=[(i,i+1) for i in range(len(blocks)-1) if blocks[i]['natural_run']==blocks[i+1]['natural_run']]
    rng=np.random.default_rng(seed);best=None
    def objective(assign):
        counts=np.stack([vectors[assign==k].sum(0) for k in range(3)])
        return float((((counts/scale-1/3)**2)*weight).sum()+.0005*sum(assign[a]!=assign[b] for a,b in edges))
    for trial in range(160):
        order=np.argsort(-vectors[:,-1]*(1+rng.uniform(-.35,.35,len(blocks))))
        a=np.full(len(blocks),-1);counts=np.zeros((3,vectors.shape[1]))
        for i in order:
            costs=[]
            for k in range(3):
                c=counts.copy();c[k]+=vectors[i]
                costs.append((((c/scale-1/3)**2)*weight).sum()+.0005*sum(a[j]>=0 and a[j]!=k for e in edges if i in e for j in e if j!=i))
            k=int(np.argmin(costs));a[i]=k;counts[k]+=vectors[i]
        # 整块交换改善类平衡与邻接风险，不拆图。
        current=objective(a)
        for _ in range(4):
            improved=False
            for i in rng.permutation(len(blocks)):
                for j in rng.permutation(len(blocks)):
                    if a[i]==a[j]:continue
                    b=a.copy();b[i],b[j]=b[j],b[i];cost=objective(b)
                    if cost<current-1e-12:a,current=b,cost;improved=True
            if not improved:break
        if best is None or current<best[0]:best=(current,a.copy())
    return best[1],best[0]


def inner_cal_blocks(blocks, seed):
    rng=np.random.default_rng(seed);v=np.stack([feature(b) for b in blocks]);total=np.maximum(v.sum(0),1)
    w=np.array([2,2,*([1]*8),4]);best=None
    for _ in range(4000):
        selected=rng.random(len(blocks))<.15
        if not selected.any() or selected.all():continue
        sums=v[selected].sum(0)
        if sums[0]==0 or sums[1]==0:continue
        cost=float((((sums/total-.15)**2)*w).sum())
        if best is None or cost<best[0]:best=(cost,selected.copy())
    if best is None:raise ValueError('完整块无法建立含昼夜的inner_cal；需要更多scene/block')
    return {b['block_id'] for b,chosen in zip(blocks,best[1]) if chosen}


def build_plan(data, meta, seed=42, max_block=32, scene_map=None):
    ids=list(meta['splits']['train'])
    if len(ids)!=784:raise ValueError('正式计划要求train784')
    groups=[]
    for tag in ['D','N']:
        ordered=sorted([x for x in ids if re.fullmatch(r'\d+[DN]',x) and x.endswith(tag)],key=lambda x:int(x[:-1]))
        for item in ordered:
            if not groups or groups[-1][-1][-1]!=tag or int(item[:-1])!=int(groups[-1][-1][:-1])+1:groups.append([])
            groups[-1].append(item)
    if sum(map(len,groups))!=len(ids):raise ValueError('无法解析所有train编号')
    natural={item:f'run{i:02d}' for i,g in enumerate(groups) for item in g}
    chunks=[]
    if scene_map:
        mapping=read_json(scene_map)
        if not set(ids)<=set(mapping):raise ValueError('scene-map必须覆盖全部train')
        for scene in sorted({mapping[x] for x in ids}):chunks.append([x for x in ids if mapping[x]==scene])
    else:
        for group in groups:
            # 等长连续分块，避免最后留下过小碎块。
            chunks.extend([x.tolist() for x in np.array_split(group,int(np.ceil(len(group)/max_block)))])
    blocks=[]
    for i,chunk in enumerate(chunks):
        hist=np.zeros(9,np.int64)
        for item in chunk:
            path=Path(data)/'Label'/(item+'.png')
            if sha256(path)!=meta['samples'][item]['sha256']['Label']:raise ValueError('train标签SHA不符')
            with Image.open(path) as im:gt=np.asarray(im)
            if not np.isin(gt,list(range(9))+[255]).all():raise ValueError('标签值越界')
            hist+=np.bincount(gt[gt<9],minlength=9)
        blocks.append({'block_id':f'b{i:03d}','ids':chunk,'start_id':chunk[0],'end_id':chunk[-1],
                       'natural_run':natural[chunk[0]] if not scene_map else 'scene_'+str(mapping[chunk[0]]),
                       'artificial_length_boundary':not bool(scene_map) and len(next(g for g in groups if chunk[0] in g))>max_block,
                       'day_count':sum(x.endswith('D') for x in chunk),'night_count':sum(x.endswith('N') for x in chunk),'histogram':hist.tolist()})
    assignment,cost=assign_blocks(blocks,seed)
    for b,k in zip(blocks,assignment):b['outer_fold']=int(k)
    folds={}
    def stats(names):
        selected=[b for b in blocks if set(b['ids'])<=set(names)]
        return {'images':len(names),'day':sum(x.endswith('D') for x in names),'night':sum(x.endswith('N') for x in names),
                'histogram':np.sum([b['histogram'] for b in selected],axis=0).tolist()}
    for k in range(3):
        target=[x for b in blocks if b['outer_fold']==k for x in b['ids']]
        rest=[b for b in blocks if b['outer_fold']!=k]
        calset=inner_cal_blocks(rest,seed+100+k)
        cal=[x for b in rest if b['block_id'] in calset for x in b['ids']]
        fit=[x for b in rest if b['block_id'] not in calset for x in b['ids']]
        folds[str(k)]={'target_ids':target,'inner_train_ids':fit,'inner_cal_ids':cal,
                       'target':stats(target),'inner_train':stats(fit),'inner_cal':stats(cal),
                       'inner_cal_fraction':len(cal)/(len(cal)+len(fit))}
    idblock={x:b for b in blocks for x in b['ids']};near=[]
    for group in groups:
        for a,b in zip(group,group[1:]):
            if idblock[a]['block_id']!=idblock[b]['block_id']:
                roles={k:('target' if a in f['target_ids'] else 'cal' if a in f['inner_cal_ids'] else 'train',
                          'target' if b in f['target_ids'] else 'cal' if b in f['inner_cal_ids'] else 'train') for k,f in folds.items()}
                near.append({'left':a,'right':b,'numeric_gap':1,'cross_outer_fold':idblock[a]['outer_fold']!=idblock[b]['outer_fold'],'nested_roles':roles})
    duplicate={}
    for item in ids:
        sig=tuple(meta['samples'][item]['sha256'][f] for f in ['RGB','Thermal'])
        duplicate.setdefault(sig,[]).append(item)
    dup=[v for v in duplicate.values() if len(v)>1]
    if any(len({idblock[x]['outer_fold'] for x in g})>1 for g in dup):raise ValueError('发现跨折完全重复RGB/T图，需先整组合并')
    return {'protocol':'mfnet_nested_block_oof_v1','manifest_sha256':meta['manifest_sha256'],'train_content_sha256':train_content_identity(meta),'seed':seed,
            'grouping':'provided complete scene-map' if scene_map else 'consecutive D/N numeric-run proxy blocks',
            'max_proxy_block_length':max_block,'scene_map_sha256':sha256(scene_map) if scene_map else None,
            'natural_runs':[{'id':f'run{i:02d}','start':g[0],'end':g[-1],'count':len(g)} for i,g in enumerate(groups)],
            'blocks':blocks,'folds':folds,'outer_balance_cost':cost,'adjacent_block_boundaries':near,
            'exact_duplicate_pairs':dup,'residual_risk':'No timestamps/GPS/verified scene IDs in default data. Numeric proxy blocks can remain visually/physically adjacent. No embargo; not a guarantee of independent scenes.',
            'inner_selection_scope':'inner balance calculated only on outer complement blocks; target labels not used for temperature/epoch selection',
            'selection':'OOF fixed epoch500; inner_cal temperature only; standalone all-train may select on external val'}


def rebind_plan(source,meta,data):
    plan=read_json(source);saved=plan.pop('payload_sha256')
    if digest(plan)!=saved:raise ValueError('原计划自身SHA失败，请重新同步；不允许重算SHA掩盖变更')
    expected=plan.get('train_content_sha256')
    actual=train_content_identity(meta)
    if not expected or expected!=actual:
        raise ValueError(f'拒绝重新绑定：train内容指纹不一致或缺失。计划={expected}；服务器={actual}。需要核对原始数据，不是改manifest SHA。')
    # 先核验服务器真实文件，防止只改manifest而没有对应像素内容。
    for index,item in enumerate(meta['splits']['train'],1):
        for folder in ['RGB','Thermal','Label']:
            if sha256(Path(data)/folder/(item+'.png'))!=meta['samples'][item]['sha256'][folder]:
                raise ValueError('拒绝重新绑定：实际文件内容不符 '+item+'/'+folder)
        if index%100==0:print('验证train内容',index,len(meta['splits']['train']),flush=True)
    before=digest({'blocks':plan['blocks'],'folds':plan['folds']})
    old_manifest=plan['manifest_sha256'];plan['manifest_sha256']=meta['manifest_sha256']
    plan['verified_binding']={'source_plan_payload_sha256':saved,'previous_manifest_sha256':old_manifest,
                              'current_manifest_sha256':meta['manifest_sha256'],'train_content_sha256':actual,
                              'fold_assignment_sha256':before,'all_train_files_checked':True,
                              'note':'Content-verified metadata binding only; no folds, inner lists or scene blocks regenerated.'}
    if digest({'blocks':plan['blocks'],'folds':plan['folds']})!=before:raise RuntimeError('重新绑定意外改变分折')
    return plan


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True);p.add_argument('--output',required=True)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--max-block',type=int,default=32);p.add_argument('--scene-map');p.add_argument('--rebind-from',help='仅在train内容与源计划完全一致时重新绑定服务器manifest；保留全部折划分')
    args=p.parse_args()
    if args.max_block<1:raise ValueError('max-block必须正数')
    out=Path(args.output)
    if out.exists():raise ValueError('计划已存在，不覆盖已冻结划分')
    meta=manifest(args.data)
    plan=rebind_plan(args.rebind_from,meta,args.data) if args.rebind_from else build_plan(args.data,meta,args.seed,args.max_block,args.scene_map)
    write_json(out,dict(plan,payload_sha256=digest(plan)))
    load_plan(out,meta)
    print('plan_payload_sha256',digest(plan),'manifest_sha256',meta['manifest_sha256'],flush=True)
    for k,f in plan['folds'].items():print(k,{s:f[s] for s in ['target','inner_train','inner_cal']},flush=True)
    print('跨外折相邻边界数',sum(x['cross_outer_fold'] for x in plan['adjacent_block_boundaries']))
    print('COMPLETE',flush=True)


if __name__=='__main__':main()
