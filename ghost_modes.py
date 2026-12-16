"""Optional lossy ghost passes. All operate on linear RGB."""
from residual import midpoint
import cv2 as cv
import numpy as np


def compress(image,mode):
    h,w=image.shape[:2]
    if h%4 or w%4:
        raise ValueError('Ghost dimensions must be multiples of four')
    if mode=='haar':
        # Two separable Haar LL projections. DC normalization is folded into
        # the block mean, so synthesis simply replicates samples.
        return cv.resize(image,(w//4,h//4),interpolation=cv.INTER_AREA)
    if mode!='dct':
        raise ValueError('Invalid spatial transform')
    # Even transform lengths on both grids, with reflected boundaries.
    padded=cv.copyMakeBorder(image,0,-h%8,0,-w%8,cv.BORDER_REFLECT)
    y,x=padded.shape[:2]
    return cv.merge([cv.idct(cv.dct(c)[:y//4,:x//4]*.25) for c in cv.split(padded)])


def compose(acc,weights,small,mode):
    low=np.zeros_like(small[0])
    for i,rgb in weights.items():
        low+=cv.multiply(small[i],tuple(map(float,rgb)))
    interp=cv.INTER_NEAREST if mode=='haar' else cv.INTER_LINEAR
    # DCT truncation can ring below zero. Clip after exposure integration.
    if mode=='dct':
        np.maximum(low,0,out=low)
    acc+=cv.resize(low,None,fx=4,fy=4,interpolation=interp)[:acc.shape[0],:acc.shape[1]]


def motion(a,b,t):
    """Bidirectional approximate inverse warps, with no recursive feedback."""
    if t==0 or t==1:
        return a if t==0 else b
    h,w=a.shape[:2]
    size=(w//4,h//4)
    def gray(src):
        return cv.cvtColor(cv.resize(src,size,interpolation=cv.INTER_AREA),cv.COLOR_RGB2GRAY)
    u,v=gray(a),gray(b)
    peak=max(u.max(),v.max())
    if not peak:
        return cv.addWeighted(a,1-t,b,t,0)
    u,v=[np.float32(255*np.sqrt(np.maximum(x/peak,0))) for x in (u,v)]
    y,x=np.mgrid[:h,:w].astype('f')
    def warp(image,first,last,fraction):
        flow=cv.calcOpticalFlowFarneback(first,last,None,.5,4,15,4,5,1.2,0)
        flow=cv.resize(flow,(w,h))
        return cv.remap(image,x-flow[:,:,0]*(fraction*w/size[0]),
                        y-flow[:,:,1]*(fraction*h/size[1]),cv.INTER_LINEAR,
                        borderMode=cv.BORDER_REPLICATE)
    return cv.addWeighted(warp(a,u,v,t),1-t,warp(b,v,u,1-t),t,0)


def reconstruct(keys,anchors,layers,mode):
    result=[]
    for j,(left,right) in enumerate(zip(anchors,anchors[1:])):
        a,b=layers[j:j+2]
        result.append(a)
        for i in range(left+1,right):
            t=(keys[i]-keys[left])/(keys[right]-keys[left])
            if mode=='motion':
                result.append(motion(a,b,t))
            elif (mode in ('cubic','residual') and j>0 and j+2<len(anchors)
                  and t==.5 and keys[anchors[j-1]]+keys[right]==2*keys[left]
                  and keys[left]+keys[anchors[j+2]]==2*keys[right]):
                result.append(midpoint(layers[j-1],a,b,layers[j+2],mode=='residual'))
            else:
                result.append(cv.addWeighted(a,1-t,b,t,0))
    return result+[layers[-1]]
