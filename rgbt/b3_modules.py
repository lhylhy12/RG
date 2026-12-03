"""CMX早期跨流注入对比：保留原FRM/FFM与预训练公共权重。"""
import torch
from torch import nn

ARMS=('B1','M1_static','M1_gate')
LEGACY_GATE_VERSION='legacy_shared_v1'
INDEPENDENT_GATE_VERSION='independent_v2'


class _EarlyRouting(nn.Module):
    def __init__(self,backbone):
        super().__init__();self.core=backbone

    def route(self,stage,xr,xt,rr,rt):
        return rr,rt,rr,rt

    def forward(self,x_rgb,x_t):
        core=self.core;outs=[];batch=x_rgb.shape[0]
        for stage in range(1,5):
            xr,h,w=getattr(core,f'patch_embed{stage}')(x_rgb)
            xt,ht,wt=getattr(core,f'extra_patch_embed{stage}')(x_t)
            if (h,w)!=(ht,wt):raise ValueError('两路阶段特征尺寸不一致')
            for block in getattr(core,f'block{stage}'):xr=block(xr,h,w)
            for block in getattr(core,f'extra_block{stage}'):xt=block(xt,h,w)
            xr=getattr(core,f'norm{stage}')(xr);xt=getattr(core,f'extra_norm{stage}')(xt)
            xr=xr.reshape(batch,h,w,-1).permute(0,3,1,2).contiguous()
            xt=xt.reshape(batch,h,w,-1).permute(0,3,1,2).contiguous()
            rr,rt=core.FRMs[stage-1](xr,xt)
            fr,ft,x_rgb,x_t=self.route(stage,xr,xt,rr,rt)
            outs.append(core.FFMs[stage-1](fr,ft))
        return outs


class StaticEarlyDecouple(_EarlyRouting):
    """S1/2: FRM输出送FFM，FRM前的纯流送下一阶段；不detach，新增参数0。"""
    def route(self,stage,xr,xt,rr,rt):
        return (rr,rt,xr,xt) if stage<=2 else (rr,rt,rr,rt)


class LegacySharedReliabilityHead(nn.Module):
    """仅兼容旧检查点：共享卷积前端、两个输出通道；不能称为完全独立门控。"""
    def __init__(self,channels,hidden=16):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(2*channels,hidden,1),nn.GELU(),
            nn.Conv2d(hidden,hidden,3,padding=1,groups=hidden),nn.GELU(),nn.Conv2d(hidden,2,1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def forward(self,xr,xt):
        return torch.sigmoid(self.net(torch.cat((xr,xt),dim=1)))


class DirectionalReliabilityHead(nn.Module):
    """一个方向的一套完整参数；接收方/供体拼接后输出一张sigmoid门图。"""
    def __init__(self,channels,hidden=16):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(2*channels,hidden,1),nn.GELU(),
            nn.Conv2d(hidden,hidden,3,padding=1,groups=hidden),nn.GELU(),nn.Conv2d(hidden,1,1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def forward(self,recipient,donor):
        return torch.sigmoid(self.net(torch.cat((recipient,donor),dim=1)))


class IndependentDirectionalGates(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.t_to_r=DirectionalReliabilityHead(channels)
        self.r_to_t=DirectionalReliabilityHead(channels)

    def forward(self,xr,xt):
        # 无共享卷积/输出参数，无g1+g2=1约束，双向可以同时打开或各自关闭。
        return torch.cat((self.t_to_r(xr,xt),self.r_to_t(xt,xr)),dim=1)


class _GatedEarlyRouting(_EarlyRouting):
    gate_class=None

    def __init__(self,backbone):
        super().__init__(backbone)
        channels=[backbone.patch_embed1.proj.out_channels,backbone.patch_embed2.proj.out_channels]
        self.gates=nn.ModuleList([self.gate_class(c) for c in channels])
        if sum(p.numel() for p in self.gates.parameters())>=50000:raise ValueError('门控参数超过0.05M预算')
        self.capture_gates=False;self.last_gates={}

    def forward(self,x_rgb,x_t):
        self.last_gates={}
        return super().forward(x_rgb,x_t)

    def route(self,stage,xr,xt,rr,rt):
        if stage<=2:
            g=self.gates[stage-1](xr,xt)
            if self.capture_gates:self.last_gates[stage]=g.detach()
            rr=xr+g[:,0:1]*(rr-xr);rt=xt+g[:,1:2]*(rt-xt)
        return rr,rt,rr,rt


class EarlySpatialGate(_GatedEarlyRouting):
    """independent_v2：S1/2两方向完整参数独立；S3/4保持原路。"""
    gate_class=IndependentDirectionalGates


class LegacyEarlySpatialGate(_GatedEarlyRouting):
    """只为严格加载历史6564参数门控检查点保留。"""
    gate_class=LegacySharedReliabilityHead


def gate_architecture_from_run(run):
    if run.get('arm')!='M1_gate':return None
    version=run.get('gate_architecture') or LEGACY_GATE_VERSION
    if version not in (LEGACY_GATE_VERSION,INDEPENDENT_GATE_VERSION):
        raise ValueError(f'未知门控架构版本: {version}')
    return version


def attach_variant(model,arm,seed=42,gate_architecture=INDEPENDENT_GATE_VERSION):
    if arm not in ARMS:raise ValueError(f'未知arm: {arm}')
    if arm=='M1_static':model.backbone=StaticEarlyDecouple(model.backbone)
    elif arm=='M1_gate':
        choices={LEGACY_GATE_VERSION:LegacyEarlySpatialGate,INDEPENDENT_GATE_VERSION:EarlySpatialGate}
        if gate_architecture not in choices:raise ValueError(f'未知门控架构版本: {gate_architecture}')
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(seed)+10000)
            model.backbone=choices[gate_architecture](model.backbone)
    return model
