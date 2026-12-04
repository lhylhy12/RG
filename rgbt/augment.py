"""B1及所有结构对比共享的单路强增强与无状态样本随机数。"""
import hashlib
import numpy as np
from PIL import Image

from .common import canonical, digest
from .data import TrainDataset, load_pair

RESERVED_FAMILIES = ('rain_streak', 'jpeg', 'thermal_contrast', 'thermal_local_inversion', 'thermal_fpn')


def paired_seed(seed, epoch, sample_id, stream):
    payload = ['rgbt_b1_paired_v1', int(seed), int(epoch), str(sample_id), stream]
    return int.from_bytes(hashlib.sha256(canonical(payload)).digest()[:8], 'little')


def validate_recipe(recipe):
    if not 0 <= recipe['clean_probability'] <= 1:
        raise ValueError('clean_probability必须在[0,1]')
    weights = recipe['kind_probabilities']
    if set(weights) != {'dropout','global','local'} or any(v < 0 for v in weights.values()) or not np.isclose(sum(weights.values()),1):
        raise ValueError('dropout/global/local条件概率必须非负且和为1')
    enabled = recipe.get('enabled_kinds', ['dropout', 'global', 'local'])
    if not isinstance(enabled, list) or len(enabled) != len(set(enabled)) or set(enabled) - set(weights):
        raise ValueError('enabled_kinds必须是不重复的dropout/global/local子集')
    if recipe['reserved_families'] != list(RESERVED_FAMILIES):
        raise ValueError('保留家族列表变化；先核对封存曝光政策')


def augmentation_probabilities(recipe):
    """实际边际概率：被禁用的增强事件归回Clean，保留原缺失抽样。"""
    validate_recipe(recipe)
    enabled = set(recipe.get('enabled_kinds', ['dropout', 'global', 'local']))
    damaged = 1.0 - recipe['clean_probability']
    weights = recipe['kind_probabilities']
    active = {k: damaged * v if k in enabled else 0.0 for k, v in weights.items()}
    return {'clean': 1.0 - sum(active.values()),
            'rgb_only': active['dropout'] / 2, 'thermal_only': active['dropout'] / 2,
            'global': active['global'], 'local': active['local']}


def _normalize_unit(a, protocol):
    return np.ascontiguousarray(((np.clip(a,0,1).astype(np.float32)-np.asarray(protocol['mean'],np.float32))/np.asarray(protocol['std'],np.float32)).transpose(2,0,1))


def _box_blur(a, k, axis):
    pads=[(0,0)]*3;pads[axis]=(k//2,k//2)
    padded=np.pad(a,pads,mode='reflect')
    sums=np.cumsum(padded,axis=axis,dtype=np.float64)
    shape=list(sums.shape);shape[axis]=1
    sums=np.concatenate((np.zeros(shape),sums),axis=axis)
    hi,lo=[slice(None)]*3,[slice(None)]*3
    hi[axis],lo[axis]=slice(k,None),slice(None,-k)
    return ((sums[tuple(hi)]-sums[tuple(lo)])/k).astype(np.float32)


def augment_pair(rgb, thermal, protocol, recipe, *, seed, epoch, sample_id):
    """仅改变一条模态；返回归一化CHW和审计信息。GT不参与退化生成。"""
    rng=np.random.default_rng(paired_seed(seed,epoch,sample_id,'strong'))
    a=np.asarray(rgb,np.float32)/255;b=np.asarray(thermal,np.float32)/255
    if b.ndim==2:b=np.repeat(b[...,None],3,2)
    if a.shape!=b.shape or a.ndim!=3 or a.shape[2]!=3:raise ValueError('RGB/T必须配对且为三通道')
    h,w=a.shape[:2];info=dict(kind='clean',operation='clean',damaged_modality=None)
    target=None;mask=np.zeros((h,w),bool)
    if rng.random() >= recipe['clean_probability']:
        target='rgb' if rng.integers(0,2)==0 else 'thermal'
        kinds=['dropout','global','local']
        kind=str(rng.choice(kinds,p=[recipe['kind_probabilities'][k] for k in kinds]))
        # 保留原随机抽样；禁用事件直接成为Clean，不改变dropout位置与方向。
        if kind in recipe.get('enabled_kinds', kinds):
            damaged=a.copy() if target=='rgb' else b.copy()
            info.update(kind=kind,damaged_modality=target)
            if kind=='dropout':
                info['operation']='normalized_zero';mask[:]=True
            elif kind=='global':
                operations=['low_light','noise','blur'] if target=='rgb' else ['noise','blur']
                op=operations[int(rng.integers(0,len(operations)))];info['operation']=op;mask[:]=True
                if op=='low_light':
                    gamma=float(rng.uniform(*recipe['rgb_gamma']));gain=float(rng.uniform(*recipe['rgb_gain']))
                    damaged=gain*damaged**gamma
                elif op=='noise':
                    sigma=float(rng.uniform(*recipe['rgb_noise_sigma' if target=='rgb' else 'thermal_noise_sigma']))
                    shape=damaged.shape if target=='rgb' else (h,w,1)
                    damaged=damaged+rng.normal(0,sigma,shape)
                else:
                    k=int(rng.choice(recipe['blur_kernels']));axis=int(rng.integers(0,2))
                    damaged=_box_blur(damaged,k,axis)
            else:
                op='glare' if target=='rgb' and rng.integers(0,2)==0 else 'cutout';info['operation']=op
                if op=='glare':
                    cy,cx=rng.uniform(0,h),rng.uniform(0,w)
                    radius=min(h,w)*rng.uniform(*recipe['glare_radius_fraction'])
                    strength=float(rng.uniform(*recipe['glare_strength']));yy,xx=np.ogrid[:h,:w]
                    alpha=strength*np.exp(-((yy-cy)**2+(xx-cx)**2)/(2*radius**2))
                    damaged=damaged*(1-alpha[...,None])+alpha[...,None];mask=alpha>=.25
                else:
                    area=h*w*rng.uniform(*recipe['cutout_area_fraction'])
                    low=max(.5,area/(h*h));high=min(2.,w*w/area)
                    aspect=float(np.exp(rng.uniform(np.log(low),np.log(high))))
                    bh,bw=min(h,max(1,round(np.sqrt(area/aspect)))),min(w,max(1,round(np.sqrt(area*aspect))))
                    y,x=int(rng.integers(0,h-bh+1)),int(rng.integers(0,w-bw+1))
                    damaged[y:y+bh,x:x+bw]=0;mask[y:y+bh,x:x+bw]=True
            if target=='rgb':a=damaged
            else:b=damaged
    a,b=_normalize_unit(a,protocol),_normalize_unit(b,protocol)
    if info['kind']=='dropout':
        (a if target=='rgb' else b).fill(0)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):raise FloatingPointError('强增强产生非有限数值')
    info['damage_mask']=mask
    return a,b,info


class StrongTrainDataset(TrainDataset):
    """保留原全局采样顺序；epoch随索引进入常驻worker，增强不依赖worker或模型RNG。"""
    def __init__(self,root,config,protocol,train_ids=None):
        super().__init__(root,config,protocol)
        self.recipe=config['strong_augment'];validate_recipe(self.recipe)
        if train_ids is not None:
            if not set(train_ids)<=set(self.meta['splits']['train']):raise ValueError('train_ids超出官方train')
            self.names=list(train_ids);self.steps=len(self.names)//config['global_batch']+1;self.set_epoch(0)

    def __getitem__(self,index):
        if isinstance(index,tuple):
            epoch,index=index
            if self.epoch!=epoch:self.set_epoch(epoch)
        item=self.names[int(self.order[index])]
        rgb,thermal,gt=load_pair(self.root,item)
        rng=np.random.default_rng(paired_seed(self.config['seed'],self.epoch,item,'geometry'))
        if rng.random()>=.5:rgb,thermal,gt=rgb[:,::-1],thermal[:,::-1],gt[:,::-1]
        scale=float(rng.choice(self.config['train_scales']))
        size=(max(1,int(rgb.shape[1]*scale)),max(1,int(rgb.shape[0]*scale)))
        rgb=np.asarray(Image.fromarray(rgb).resize(size,Image.Resampling.BILINEAR))
        thermal=np.asarray(Image.fromarray(thermal).resize(size,Image.Resampling.BILINEAR))
        gt=np.asarray(Image.fromarray(gt).resize(size,Image.Resampling.NEAREST))
        ch,cw=self.config['crop_size'];h,w=gt.shape
        y,x=int(rng.integers(0,max(1,h-ch+1))),int(rng.integers(0,max(1,w-cw+1)))
        rgb,thermal,gt=rgb[y:y+ch,x:x+cw],thermal[y:y+ch,x:x+cw],gt[y:y+ch,x:x+cw]
        a,b,_=augment_pair(rgb,thermal,self.protocol,self.recipe,seed=self.config['seed'],epoch=self.epoch,sample_id=item)
        ph,pw=max(0,ch-gt.shape[0]),max(0,cw-gt.shape[1])
        a=np.pad(a,((0,0),(0,ph),(0,pw)));b=np.pad(b,((0,0),(0,ph),(0,pw)))
        gt=np.pad(gt,((0,ph),(0,pw)),constant_values=255)
        return np.ascontiguousarray(a),np.ascontiguousarray(b),np.ascontiguousarray(gt,dtype=np.int64)

    def input_plan_sha256(self):
        return digest(dict(seed=self.config['seed'],epoch=self.epoch,normalization=self.protocol,
            geometry=dict(scales=self.config['train_scales'],crop=self.config['crop_size']),recipe=self.recipe,
            order=[dict(sample_id=self.names[int(i)],geometry_seed=paired_seed(self.config['seed'],self.epoch,self.names[int(i)],'geometry'),
                        strong_seed=paired_seed(self.config['seed'],self.epoch,self.names[int(i)],'strong')) for i in self.order]))
