"""Two-scale ghost compositing with a measured residual on each key."""
import cv2 as cv
import numpy as np

from loss_budget import bounded_halo,linear_budget


def split_budget(levels,g):
    # Positive and negative errors have different display limits.
    if not 0<=2*g<=levels:
        raise ValueError('Invalid ghost allowance')
    ghost=linear_budget(g)
    h=linear_budget(levels-g)-ghost
    return 255*(.75*h/(1+.75*h))**(1/2.2),ghost


def shrink(image,factor):
    h,w=image.shape[:2]
    return cv.resize(image,(w//factor,h//factor),interpolation=cv.INTER_AREA)


def residual(image,small):
    return image-cv.resize(small,image.shape[1::-1],interpolation=cv.INTER_LINEAR)


def tile_peaks(diff,flux,tile):
    h,w=diff.shape[:2]
    rows=abs(diff).reshape(h//tile,tile,w,3).max(axis=1)
    peaks=rows.reshape(h//tile,w//tile,tile,3).max(axis=2)
    return (peaks*flux).max(axis=2)


def runs(mask,tile):
    for row,line in enumerate(mask):
        edges=np.flatnonzero(np.diff(np.r_[False,line,False]))
        for left,right in edges.reshape(-1,2):
            yield np.s_[row*tile:(row+1)*tile,left*tile:right*tile]


class GhostPyramid:
    def __init__(self,layers,flux,wings,peak,levels,samples,tile=60):
        h,w=layers[0].shape[:2]
        if h%tile or w%tile or min(h,w)<4:
            raise ValueError('Tile must divide image dimensions')
        self.factor=1
        self.g=0
        self.fraction=0.
        self.halo=bounded_halo(wings,peak,levels)
        self.small=[]
        self.patches=[]
        if not levels:
            return

        # Estimate relative work, in units of one full-frame RGB multiply-add.
        best=2+samples*len(self.halo[0])**2/(h*w)
        # A square excludes whole rows or columns. Their maxima suffice to
        # predict the radius without building a mask for every candidate.
        n=len(wings)//2
        edges=np.maximum(wings.max(axis=(0,2)),wings.max(axis=(1,2))).astype(float)*peak
        distances=abs(np.arange(len(wings))-n)
        options=[]
        for g in range(1,levels//2+1):
            limit,tol=split_budget(levels,g)
            hard=distances[edges>linear_budget(limit)].max(initial=0)
            r=min(n,hard+max(8,hard//6)) if peak and limit else n
            options.append((g,tol,limit,samples*(2*r+1)**2/(h*w)))
        for factor in (2,4):
            small=[shrink(a,factor) for a in layers]
            peaks=np.stack([tile_peaks(residual(a,b),flux,tile)
                            for a,b in zip(layers,small)])
            for g,tol,limit,halo_cost in options:
                active=peaks>tol
                fraction=float(active.mean())
                base=.5+2*(1/factor**2+fraction)
                cost=base+halo_cost
                if cost<best:
                    best=cost
                    self.factor,self.g,self.fraction=factor,g,fraction
                    chosen_limit,self.small=limit,small
                    selected=active
        if self.factor>1:
            self.halo=bounded_halo(wings,peak,chosen_limit)
            for a,b,mask in zip(layers,self.small,selected):
                patches=[]
                if mask.any():
                    diff=residual(a,b)
                    for region in runs(mask,tile):
                        patches.append((region,diff[region].copy()))
                self.patches.append(patches)

    def add(self,acc,weights):
        low=np.zeros_like(self.small[0])
        for idx,rgb in weights.items():
            color=tuple(map(float,rgb))
            low+=cv.multiply(self.small[idx],color)
            for region,detail in self.patches[idx]:
                acc[region]+=cv.multiply(detail,color)
        acc+=cv.resize(low,acc.shape[1::-1],interpolation=cv.INTER_LINEAR)
