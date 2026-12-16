"""Measure transport before encoding, and dense diffraction independently."""
import json
import sys
from statistics import median
from time import perf_counter

import cv2 as cv
import numpy as np

from sunlight import (F,H,N,W,camera,diffraction,disc,finite_psf,illuminate,
                      integrate_core,separate)
from transport import RayBundle,SeparablePSF


def timed(fn):
    result=fn()
    times=[]
    for _ in range(3):
        start=perf_counter()
        result=fn()
        times.append(perf_counter()-start)
    return result,median(times)*1000


def relative(a,b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(a))


def dense(kernel):
    # A sun and a field of small bright reflections.
    rng=np.random.default_rng(37)
    field=np.zeros((H,W,3),'f')
    field[rng.integers(H,size=700),rng.integers(W,size=700)]=rng.random((700,3))
    field[200,350]=100
    def full():
        return cv.merge([cv.filter2D(a,-1,b[::-1,::-1],borderType=cv.BORDER_CONSTANT)
                         for a,b in zip(cv.split(field),cv.split(kernel))])
    ref,ms=timed(full)
    result={'full_ms':ms}
    for rank in [1,2,4,8,16,32]:
        model=SeparablePSF(kernel,rank)
        output,ms=timed(lambda:model.apply(field))
        result[rank]=dict(ms=ms,relative_l2=relative(ref,output),
                          negative_fraction=float(-output[output<0].sum()/ref.sum()))
    return result


def transport(path,kernel):
    hdr=cv.imread(path,cv.IMREAD_UNCHANGED)[:,:,::-1]
    _,_,latitude,directions=separate(hdr)
    h,w=hdr.shape[:2]
    y,x=np.mgrid[:H+1:4,:W+1:4].astype('f')
    u,v=(x-W/2)/F,(H/2-y)/F
    peak=0.
    groups=0
    err=signal=steps=0.
    previous=None
    for frame in range(N):
        if frame%8==0:
            bundle=RayBundle(u,v,camera(frame+3.5,latitude)[1])
        ref=np.zeros((285,285,3),'f')
        out=np.zeros_like(ref)
        center=np.rint(camera(frame,latitude)[2])-142
        exposures={}
        for k in range(4):
            yaw,pitch,source,_=camera(frame+((k+.5)/4-.5)*.25,latitude)
            lon,lat=bundle.angles(yaw,pitch)
            forward=np.cos(pitch)-v*np.sin(pitch)
            up=np.sin(pitch)+v*np.cos(pitch)
            dx=(np.arctan2(u,forward)-yaw-lon)*w/(2*np.pi)
            dy=(np.arctan2(up,np.hypot(u,forward))-lat)*h/np.pi
            peak=max(peak,float(np.max(np.hypot(dx,dy))))
            x,y,power=disc(directions,yaw,pitch)
            points=(x-center[0],y-center[1],power)
            pos,core=finite_psf(kernel,points,source-center)
            illuminate(ref,pos,core,1.)
            exposures.setdefault(tuple(pos),[]).append(points)
        groups+=len(exposures)
        integrate_core(out,kernel,exposures,1.)
        diff=out-ref
        signal+=np.sum(ref**2,dtype=float)
        err+=np.sum(diff**2,dtype=float)
        if previous is not None:
            steps+=np.sum((diff-previous)**2,dtype=float)
        previous=diff
    return dict(max_uv_pixels=peak,groups=groups,samples=4*N,
                core_relative_l2=np.sqrt(err/signal),core_step_over_signal=np.sqrt(steps/signal))


if __name__=='__main__':
    cv.setNumThreads(1)
    kernel=diffraction(rotation=12)
    print(json.dumps(dict(transport=transport(sys.argv[1],kernel),dense=dense(kernel)),indent=2))
