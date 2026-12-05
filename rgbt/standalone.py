"""单流MiT-B2经验参照；无FRM/FFM，几何种子沿用B1，不修改任何vendor代码。"""
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from .model import build_model, state_dict_from_checkpoint
from .common import digest, manifest, read_json, sha256
from .augment import paired_seed
from .data import TrainDataset
from .robustness import normalize, confusion, score
from .runtime import model_state_sha


class SingleBackbone(nn.Module):
    def __init__(self, original):
        super().__init__()
        for i in range(1, 5):
            for prefix in ('patch_embed', 'block', 'norm'):
                setattr(self, prefix + str(i), getattr(original, prefix + str(i)))

    def forward(self, x):
        result = []
        for i in range(1, 5):
            x, h, w = getattr(self, f'patch_embed{i}')(x)
            for block in getattr(self, f'block{i}'):
                x = block(x, h, w)
            x = getattr(self, f'norm{i}')(x)
            x = x.transpose(1, 2).reshape(x.shape[0], -1, h, w).contiguous()
            result.append(x)
        return result


class Standalone(nn.Module):
    def __init__(self, sync_bn=False):
        super().__init__()
        base = build_model(9, sync_bn=sync_bn)
        self.backbone = SingleBackbone(base.backbone)
        self.decode_head = base.decode_head
        self.criterion = nn.CrossEntropyLoss(ignore_index=255)
        if any('FRM' in n or 'FFM' in n or 'extra_' in n for n, _ in self.named_parameters()):
            raise RuntimeError('独立参照包含双流/融合参数')

    def forward(self, x, label=None):
        logits = F.interpolate(self.decode_head(self.backbone(x)), size=x.shape[-2:], mode='bilinear', align_corners=False)
        return self.criterion(logits, label.long()) if label is not None else logits


def load_pretrained(model, path):
    raw = state_dict_from_checkpoint(path)
    target = model.backbone.state_dict()
    if set(target) - set(raw) or any(target[k].shape != raw[k].shape for k in target):
        raise ValueError('ImageNet单流覆盖/shape不符')
    if set(raw) - set(target) - {'head.weight', 'head.bias'}:
        raise ValueError('未知ImageNet权重键，不接受HF格式改名冒充')
    model.backbone.load_state_dict({k: raw[k] for k in target}, strict=True)
    if any(not torch.equal(v, raw[k]) for k, v in model.backbone.state_dict().items()):
        raise RuntimeError('预训练值不一致')
    return {'sha256': sha256(path), 'loaded_encoder_keys': len(target), 'strict': True}


def local_code_sha():
    root = Path(__file__).resolve().parents[1]
    files = [root/'rgbt/standalone.py', root/'train_standalone.py', root/'tools/standalone_oof.py', root/'tools/make_mfnet_oof_split.py']
    return digest({p.relative_to(root).as_posix(): sha256(p) for p in files})


def train_content_identity(meta):
    """仅绑定OOF实际使用的train顺序、类别与准备后像素内容；不含路径/告警等元数据。"""
    names=meta['splits']['train']
    return digest({'schema':'mfnet_prepared_train_content_v1','dataset':meta['dataset'],
                   'class_names':meta['class_names'],'label_mapping':meta.get('label_mapping'),
                   'train_ids_in_order':names,
                   'samples':{item:{'height':meta['samples'][item]['height'],
                                    'width':meta['samples'][item]['width'],
                                    'sha256':{k:meta['samples'][item]['sha256'][k] for k in ['RGB','Thermal','Label']}}
                              for item in names}})


def load_plan(path, meta):
    plan = read_json(path)
    checksum = plan.pop('payload_sha256')
    actual=digest(plan)
    if actual != checksum:
        raise ValueError(f'OOF计划文件内容校验失败：保存SHA={checksum}，实际SHA={actual}。请重新同步原计划；不能手工改SHA。')
    if plan['manifest_sha256'] != meta['manifest_sha256']:
        match = ('一致，可用--rebind-from验证后绑定' if plan.get('train_content_sha256')==train_content_identity(meta) else '不一致或缺少验证指纹，禁止直接改SHA') if 'train_content_sha256' in plan else '计划缺少内容验证指纹'
        raise ValueError(f'OOF计划与服务器manifest不同：计划绑定={plan["manifest_sha256"]}，当前数据={meta["manifest_sha256"]}；train内容：{match}。使用已验证计划执行make_mfnet_oof_split.py --rebind-from，或检查数据版本。')
    if 'train_content_sha256' in plan and plan['train_content_sha256']!=train_content_identity(meta):
        raise ValueError('计划train内容指纹不符：类别、顺序、图像或标签版本发生变化')
    train = set(meta['splits']['train']); folds = plan['folds']
    if set(folds) != {'0', '1', '2'} or set().union(*(set(f['target_ids']) for f in folds.values())) != train:
        raise ValueError('外折未完整覆盖train')
    for k, fold in folds.items():
        a,b,c = map(set, (fold['target_ids'],fold['inner_train_ids'],fold['inner_cal_ids']))
        if a & b or a & c or b & c or a|b|c != train:
            raise ValueError('嵌套OOF分组重叠或漏图')
        if len(a)!=len(fold['target_ids']) or len(b)!=len(fold['inner_train_ids']) or len(c)!=len(fold['inner_cal_ids']):
            raise ValueError('嵌套OOF图像重复')
        for block in plan['blocks']:
            memberships = [set(block['ids']) & s for s in (a,b,c)]
            if sum(bool(s) for s in memberships) != 1:
                raise ValueError('完整场景块被拆散')
    plan['payload_sha256'] = checksum
    return plan


def partition(meta, plan, fold):
    if fold is None:
        return list(meta['splits']['train']), list(meta['splits']['val']), []
    f = plan['folds'][str(fold)]
    return f['inner_train_ids'], [], f['inner_cal_ids']


def read_single(root, item, modality, labels=True):
    folder = {'rgb':'RGB','thermal':'Thermal'}[modality]
    root = Path(root)
    with Image.open(root/folder/(item+'.png')) as im:
        image = np.array(im.convert('RGB'))
    if not labels:
        return image
    with Image.open(root/'Label'/(item+'.png')) as im:
        gt = np.array(im)
    if image.shape[:2] != gt.shape or not np.isin(gt, list(range(9))+[255]).all():
        raise ValueError('图像/标签非法: ' + item)
    return image, gt


class ReferenceDataset(TrainDataset):
    def __init__(self, root, config, protocol, names, modality):
        super().__init__(root, config, protocol)
        self.names = list(names); self.modality = modality
        if not set(names) <= set(self.meta['splits']['train']):
            raise ValueError('训练样本不是train子集')
        self.steps = len(names)//config['global_batch']+1
        self.set_epoch(0)

    def __getitem__(self, index):
        if isinstance(index, tuple):
            epoch,index=index
            if self.epoch != epoch: self.set_epoch(epoch)
        item = self.names[int(self.order[index])]
        image,gt = read_single(self.root, item, self.modality)
        rng = np.random.default_rng(paired_seed(self.config['seed'], self.epoch, item, 'geometry'))
        if rng.random() >= .5: image,gt=image[:,::-1],gt[:,::-1]
        scale = float(rng.choice(self.config['train_scales']))
        size=(max(1,int(image.shape[1]*scale)),max(1,int(image.shape[0]*scale)))
        image=np.asarray(Image.fromarray(image).resize(size,Image.Resampling.BILINEAR))
        gt=np.asarray(Image.fromarray(gt).resize(size,Image.Resampling.NEAREST))
        ch,cw=self.config['crop_size'];h,w=gt.shape
        y,x=int(rng.integers(0,max(1,h-ch+1))),int(rng.integers(0,max(1,w-cw+1)))
        image,gt=image[y:y+ch,x:x+cw],gt[y:y+ch,x:x+cw]
        image=normalize(image,self.protocol)
        ph,pw=max(0,ch-gt.shape[0]),max(0,cw-gt.shape[1])
        image=np.pad(image,((0,0),(0,ph),(0,pw)))
        gt=np.pad(gt,((0,ph),(0,pw)),constant_values=255)
        return np.ascontiguousarray(image),np.ascontiguousarray(gt,dtype=np.int64)


def inference_setup():
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True,warn_only=True)


@torch.inference_mode()
def predict_single(model, root, item, modality, protocol, device):
    image,gt=read_single(root,item,modality)
    x=torch.from_numpy(normalize(image,protocol)[None]).to(device)
    logits=model(x)[0]
    if not torch.isfinite(logits).all(): raise FloatingPointError('参照非有限logits')
    return logits,gt


@torch.inference_mode()
def evaluate_reference(model, root, names, modality, protocol, device, rank=0, world=1):
    model.eval(); hist=np.zeros((9,9),np.int64)
    for item in names[rank::world]:
        logits,gt=predict_single(model,root,item,modality,protocol,device)
        hist+=confusion(gt,logits.argmax(0).cpu().numpy(),9)
    if world>1:
        import torch.distributed as dist
        tensor=torch.tensor(hist,device=device);dist.all_reduce(tensor);hist=tensor.cpu().numpy()
    return score(hist)


class ECE:
    """15等宽top-label ECE；前景/背景由GT分组，不按预测类别分组。"""
    def __init__(self, bins=15):
        self.bins=bins;self.acc={g:np.zeros((3,bins),np.float64) for g in ['all','foreground','background']}
    def add(self, confidence, correct, gt):
        for group,mask in [('all',(gt>=0)&(gt<9)),('foreground',(gt>0)&(gt<9)),('background',gt==0)]:
            c=np.asarray(confidence)[mask];r=np.asarray(correct)[mask]
            idx=np.minimum((c*self.bins).astype(int),self.bins-1)
            self.acc[group][0]+=np.bincount(idx,minlength=self.bins)
            self.acc[group][1]+=np.bincount(idx,weights=c,minlength=self.bins)
            self.acc[group][2]+=np.bincount(idx,weights=r,minlength=self.bins)
    def export(self):
        result={}
        for group,(n,c,r) in self.acc.items():
            total=int(n.sum());valid=n>0
            result[group]={'pixels':total,'ECE':float(np.abs(r[valid]-c[valid]).sum()/total) if total else None,
                           'bins':self.bins,'counts':n.tolist(),'sum_confidence':c.tolist(),'sum_correct':r.tolist()}
        return result
