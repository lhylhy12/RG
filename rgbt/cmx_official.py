"""Public CMX OpenCV preprocessing/evaluation semantics; vendor is read-only."""
import math
import random
from pathlib import Path
import numpy as np
import torch


def cv_module():
    try:import cv2
    except ImportError as e:raise ImportError('Official CMX path requires OpenCV: pip install opencv-python-headless==4.10.0.84') from e
    return cv2


def load_official_pair(root,item,color_order='bgr'):
    cv=cv_module();root=Path(root)
    # Exact upstream flag usage: COLOR_BGR2RGB is passed to imread, NOT cvtColor.
    rgb=cv.imread(str(root/'RGB'/(item+'.png')),cv.COLOR_BGR2RGB)
    thermal=cv.imread(str(root/'Thermal'/(item+'.png')),cv.IMREAD_GRAYSCALE)
    gt=cv.imread(str(root/'Label'/(item+'.png')),cv.IMREAD_GRAYSCALE)
    if rgb is None or thermal is None or gt is None:raise FileNotFoundError('missing/unreadable RGB/T/Label: '+item)
    if rgb.shape[:2]!=gt.shape or thermal.shape!=gt.shape:raise ValueError('RGB/T/GT shape mismatch')
    if not np.isin(gt,list(range(9))+[255]).all():raise ValueError('MFNet labels must stay 0..8/255; do not subtract one')
    thermal=cv.merge([thermal]*3)
    if color_order=='rgb':rgb=rgb[:,:,::-1].copy()
    elif color_order!='bgr':raise ValueError('unsupported color order')
    return rgb,thermal,gt


def normalize_hwc(image,protocol):
    # Upstream normalizes in float64, then converts the final network tensor to fp32.
    return (image.astype(np.float64)/255.-np.asarray(protocol['mean'],np.float64))/np.asarray(protocol['std'],np.float64)


def pad_center(a,shape,value=0):
    cv=cv_module();dh=max(0,shape[0]-a.shape[0]);dw=max(0,shape[1]-a.shape[1])
    margin=(dh//2,dh-dh//2,dw//2,dw-dw//2)
    return cv.copyMakeBorder(a,*margin,cv.BORDER_CONSTANT,value=value),margin


def train_preprocess(rgb,t,gt,config,protocol,seed,*,crop_transform=None):
    cv=cv_module();rng=random.Random(int(seed))
    if rng.random()>=.5:rgb,gt,t=cv.flip(rgb,1),cv.flip(gt,1),cv.flip(t,1)
    scale=rng.choice(config['train_scales']);h,w=rgb.shape[:2];size=(int(w*scale),int(h*scale))
    rgb=cv.resize(rgb,size,interpolation=cv.INTER_LINEAR);gt=cv.resize(gt,size,interpolation=cv.INTER_NEAREST);t=cv.resize(t,size,interpolation=cv.INTER_LINEAR)
    raw_rgb,raw_t=rgb,t
    rgb=normalize_hwc(rgb,protocol);t=normalize_hwc(t,protocol);h,w=gt.shape;ch,cw=config['crop_size']
    # Inclusive upper endpoint mirrors generate_random_crop_pos in public source.
    y=rng.randint(0,h-ch+1) if h>ch else 0;x=rng.randint(0,w-cw+1) if w>cw else 0
    rgb,t=rgb[y:y+ch,x:x+cw],t[y:y+ch,x:x+cw]
    if crop_transform is not None:
        rgb,t=crop_transform(raw_rgb[y:y+ch,x:x+cw],raw_t[y:y+ch,x:x+cw],rgb,t)
    rgb,_=pad_center(rgb,(ch,cw));t,_=pad_center(t,(ch,cw));gt,_=pad_center(gt[y:y+ch,x:x+cw],(ch,cw),255)
    return np.ascontiguousarray(rgb.transpose(2,0,1),dtype=np.float32),np.ascontiguousarray(t.transpose(2,0,1),dtype=np.float32),np.ascontiguousarray(gt,dtype=np.int64)


class OfficialPredictor:
    def __init__(self,model,protocol,device,crop=(480,640),stride_rate=2/3):
        self.model,self.protocol,self.device=model,protocol,device;self.crop=tuple(crop);self.stride_rate=stride_rate;self.forwards=0

    @torch.inference_mode()
    def patch(self,a,b,flip):
        a=torch.from_numpy(np.ascontiguousarray(a.transpose(2,0,1)[None],dtype=np.float32)).to(self.device)
        b=torch.from_numpy(np.ascontiguousarray(b.transpose(2,0,1)[None],dtype=np.float32)).to(self.device)
        z=self.model(a,b)[0];self.forwards+=1
        if flip:z=z+self.model(a.flip(-1),b.flip(-1))[0].flip(-1);self.forwards+=1
        score=torch.exp(z)
        if not torch.isfinite(score).all():raise FloatingPointError('upstream exp(logits) overflow/nonfinite; cannot silently change score fusion')
        return score

    def predict(self,rgb,t,scales=(1.,),flip=False):
        cv=cv_module();h,w=rgb.shape[:2];total=np.zeros((h,w,9),np.float64)
        ch,cw=self.crop;sh,sw=math.ceil(ch*self.stride_rate),math.ceil(cw*self.stride_rate)
        for s in scales:
            a=cv.resize(rgb,None,fx=s,fy=s,interpolation=cv.INTER_LINEAR);b=cv.resize(t,None,fx=s,fy=s,interpolation=cv.INTER_LINEAR)
            nh,nw=a.shape[:2]
            if nw<=cw or nh<=ch:
                na,margin=pad_center(normalize_hwc(a,self.protocol),self.crop);nb,_=pad_center(normalize_hwc(b,self.protocol),self.crop)
                z=self.patch(na,nb,flip);top,bottom,left,right=margin
                z=z[:,top:z.shape[1]-bottom,left:z.shape[2]-right]
            else:
                # Upstream adds overlapping crop scores without dividing by coverage.
                a,margin=pad_center(a,self.crop);b,_=pad_center(b,self.crop);ph,pw=a.shape[:2]
                z=torch.zeros(9,ph,pw,device=self.device,dtype=torch.float32)
                for iy in range(math.ceil((ph-ch)/sh)+1):
                    for ix in range(math.ceil((pw-cw)/sw)+1):
                        # Preserve the public evaluator's rectangular-window H/W
                        # index swap verbatim (including possible negative starts).
                        # Fixing it would be a DIFFERENT evaluation protocol.
                        ex,ey=min(ix*sh+ch,pw),min(iy*sw+cw,ph);x,y=ex-ch,ey-cw
                        na,tm=pad_center(normalize_hwc(a[y:ey,x:ex],self.protocol),self.crop)
                        nb,_=pad_center(normalize_hwc(b[y:ey,x:ex],self.protocol),self.crop)
                        tile=self.patch(na,nb,flip);top,bottom,left,right=tm
                        tile=tile[:,top:tile.shape[1]-bottom,left:tile.shape[2]-right]
                        z[:,y:ey,x:ex]+=tile
                top,bottom,left,right=margin;z=z[:,top:z.shape[1]-bottom,left:z.shape[2]-right]
            score=z.permute(1,2,0).cpu().numpy()
            total+=cv.resize(score,(w,h),interpolation=cv.INTER_LINEAR)
        return total.argmax(2)


def official_score(hist):
    hist=np.asarray(hist,np.int64);union=hist.sum(0)+hist.sum(1)-np.diag(hist)
    iou=np.divide(np.diag(hist),union,out=np.full(9,np.nan),where=union>0)
    return {'mIoU':float(np.nanmean(iou)) if np.isfinite(iou).any() else None,
            'IoU_per_class':[float(x) if np.isfinite(x) else None for x in iou],
            'absent_union_classes':np.flatnonzero(union==0).tolist(),'zero_union_policy':'upstream nanmean excludes zero-union classes',
            'confusion_matrix':hist.tolist(),'evaluated_pixels':int(hist.sum())}
