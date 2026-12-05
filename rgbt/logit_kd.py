"""Arm2 H0: original Moddrop geometry/CE, uniform missing-pixel logit KD only."""
import copy
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from .augment import StrongTrainDataset, augment_pair, augmentation_probabilities
from .common import digest


class KDTrainDataset:
    def __init__(self, root, config, protocol):
        expected={'clean':.8,'rgb_only':.1,'thermal_only':.1,'global':0.,'local':0.}
        if augmentation_probabilities(config['strong_augment']) != expected:
            raise ValueError('Arm2 requires unchanged 80/10/10 Moddrop recipe')
        self.plan=StrongTrainDataset(root,config,protocol)
        clean=copy.deepcopy(config);clean['strong_augment']['enabled_kinds']=[]
        self.clean=StrongTrainDataset(root,clean,protocol)
        self.recipe=config['strong_augment'];self.config=config;self.protocol=protocol
        self.steps=self.plan.steps

    def __len__(self):return len(self.plan)
    def set_epoch(self, epoch):self.plan.set_epoch(epoch);self.clean.set_epoch(epoch)
    def input_plan_sha256(self):return self.plan.input_plan_sha256()

    def __getitem__(self,index):
        if isinstance(index,tuple):
            epoch,index=index
            if self.plan.epoch!=epoch:self.set_epoch(epoch)
        # Parent clean pipeline supplies exactly the same flip, scale, crop and padding.
        ac,bc,gt=self.clean[index]
        item=self.plan.names[int(self.plan.order[index])]
        dummy=np.zeros((1,1,3),np.uint8)
        _,_,info=augment_pair(dummy,dummy,self.protocol,self.recipe,
            seed=self.config['seed'],epoch=self.plan.epoch,sample_id=item)
        a,b=ac.copy(),bc.copy();regime=0
        if info['kind']=='dropout':
            if info['damaged_modality']=='thermal':b.fill(0);regime=1 # RGB only
            else:a.fill(0);regime=2 # Thermal only
        return a,b,gt,ac,bc,regime


def missing_pixel_count(gt,regime):
    count=(((gt>=0)&(gt<9)) & (regime[:,None,None]!=0)).sum()
    if dist.is_initialized():dist.all_reduce(count)
    return count


def uniform_kd(student,teacher,gt,regime,global_count,tau=2.):
    # DDP averages gradients: local sum * world / global N produces the global mean.
    work_dtype=torch.float64 if student.dtype==torch.float64 else torch.float32
    z=student.to(work_dtype)
    mask=((gt>=0)&(gt<9)) & (regime[:,None,None]!=0)
    if int(global_count)==0:
        return z.sum()*0. # graph-connected zero; all ranks took the same global decision
    if teacher is None:raise ValueError('global missing count > 0 requires teacher logits')
    t=teacher.detach().to(work_dtype)
    student_log=F.log_softmax(z/tau,dim=1)
    teacher_log=F.log_softmax(t/tau,dim=1)
    kl=F.kl_div(student_log,teacher_log,reduction='none',log_target=True).sum(1)
    world=dist.get_world_size() if dist.is_initialized() else 1
    return kl.masked_select(mask).sum()*(tau*tau*world)/global_count.clamp_min(1)


def check_ddp_gradient(device):
    """No CMX changes. Test the loss/reduction with deterministic linear logits, no BN/dropout.
    CE valid counts are equal across ranks, preserving historical per-rank CE mean.
    Tests missing/clean mix, all-clean N=0, and unequal missing pixels due to ignores.
    """
    world=dist.get_world_size() if dist.is_initialized() else 1
    rank=dist.get_rank() if dist.is_initialized() else 0
    if world not in (1,2):raise ValueError('Arm2 gradient preflight supports one/two ranks only')
    dtype=torch.float64
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__();self.head=nn.Conv2d(3,9,1,bias=True,dtype=dtype)
        def forward(self,x):return self.head(x)
    # fork_rng prevents the preflight from changing student initialization/dropout RNG.
    devices=[device.index if device.index is not None else torch.cuda.current_device()] if device.type=='cuda' else []
    with torch.random.fork_rng(devices=devices):
        net=Tiny().to(device)
        with torch.no_grad():
            net.head.weight.copy_(torch.linspace(-.3,.4,27,dtype=dtype,device=device).reshape(9,3,1,1))
            net.head.bias.copy_(torch.linspace(-.1,.2,9,dtype=dtype,device=device))
        ref=copy.deepcopy(net)
        ddp=torch.nn.parallel.DistributedDataParallel(net,device_ids=[device.index] if device.type=='cuda' else None) if world>1 else net
        x=torch.linspace(-1,1,4*3*3*4,dtype=dtype,device=device).reshape(4,3,3,4)
        y=(torch.arange(48,device=device).reshape(4,3,4)%9).long()
        # Two invalid pixels per rank (one in each sample); CE counts equal.
        y[:,0,0]=255
        teacher=(x.sum(1,keepdim=True)*torch.linspace(-.5,.7,9,dtype=dtype,device=device)[None,:,None,None]).detach()
        cases=[[0,0,1,2],[0,0,0,0],[1,0,2,1]];records=[]
        lo=rank*2 if world==2 else 0;hi=lo+2 if world==2 else 4
        for case in cases:
            regime=torch.tensor(case,device=device);net.zero_grad(set_to_none=True);ref.zero_grad(set_to_none=True)
            z=ddp(x[lo:hi]);n=missing_pixel_count(y[lo:hi],regime[lo:hi])
            ce=F.cross_entropy(z,y[lo:hi],ignore_index=255)
            kd=uniform_kd(z,teacher[lo:hi] if int(n)>0 else None,y[lo:hi],regime[lo:hi],n)
            (ce+kd).backward()
            rz=ref(x);mask=(y!=255)&(regime[:,None,None]!=0);total=int(mask.sum())
            rk=(F.kl_div(F.log_softmax(rz/2,1),F.log_softmax(teacher/2,1),log_target=True,reduction='none').sum(1)[mask].sum()*4/total) if total else rz.sum()*0
            (F.cross_entropy(rz,y,ignore_index=255)+rk).backward()
            maximum=0.
            for p,q in zip(net.parameters(),ref.parameters()):
                maximum=max(maximum,float((p.grad-q.grad).abs().max()))
                if not torch.allclose(p.grad,q.grad,atol=1e-12,rtol=1e-10):raise RuntimeError('single/DDP KD gradient mismatch')
            if int(n)!=total:raise RuntimeError('global missing pixel count mismatch')
            records.append({'regimes':case,'global_missing_pixels':total,'max_abs_gradient_error':maximum,'passed':True})
        return {'world_size':world,'cases':records,'dtype':'float64','atol':1e-12,'rtol':1e-10,
                'scope':'loss/reduction only; equal CE valid counts per rank; not BN/Dropout/AMP bitwise equivalence',
                'historical_CE':'rank-local valid-pixel mean, then DDP gradient mean; arbitrary unequal CE valid counts are not globally normalized'}
