"""Batched version of the air-spaced triplet, using the same surface itinerary."""
import ctypes as ct
import os
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

from lens import (FOCAL,PAIRS,SENSOR,STOP_SCALE,SURFACES,film_reflectance,
                  indices,samples,steps)


def simd_mode(enabled=True):
    if not enabled:
        return 0
    if os.environ.get('LUMA_EXPERIMENTAL_AVX512')=='1':
        if not library().bundle_avx512():
            raise RuntimeError('Experimental tracing requires AVX-512F')
        return 2
    return 1


@lru_cache(maxsize=1)
def library():
    try:
        lib=ct.CDLL(str(Path(__file__).with_name('ray_bundle.so').resolve()))
    except OSError as exc:
        raise RuntimeError('Cannot load ray_bundle.so. Run make ray_bundle.so first.') from exc
    p,i,d=ct.c_void_p,ct.c_int,ct.c_double
    lib.trace_sparse.argtypes=[p,p,p,p,i,i,p,p,i,p,p,i,p,p,p,i,p,i,d,d,d,d,i]
    lib.trace_sparse.restype=i
    return lib


@lru_cache(maxsize=32)
def tree(pairs=PAIRS):
    """Pack a prefix tree in parent-first order. -1 is the sensor, -2 is absent."""
    nodes=[]
    def append(paths,forward):
        if not paths:
            return -2
        if not paths[0]:
            assert paths==[()]
            return -1
        surface=paths[0][0][0]
        assert all(path[0][0]==surface for path in paths)
        idx=len(nodes)
        nodes.append(None)
        straight=append([p[1:] for p in paths if not p[0][1]],forward)
        reflected=append([p[1:] for p in paths if p[0][1]],-forward)
        nodes[idx]=(surface,forward,straight,reflected)
        return idx
    if not pairs or not set(pairs)<=set(PAIRS) or len(set(pairs))!=len(pairs):
        raise ValueError('Expected distinct triplet reflection pairs')
    append([steps(pair) for pair in pairs],1)
    result=np.array(nodes,dtype=np.int32)
    result.flags.writeable=False
    return result


@lru_cache(maxsize=40)
def materials(nm,film_nm,intervals):
    media=np.array(indices(nm),dtype=np.float64)
    cosines=np.linspace(0,1,intervals+1)
    tables=np.zeros((len(SURFACES),intervals+1))
    curves={}
    for i,(_,r,_,_) in enumerate(SURFACES):
        if r:
            ni,nt=media[i:i+2]
            if min(ni,nt)!=1:
                raise ValueError('Expected air on one side of each interface')
            glass=max(ni,nt)
            if glass not in curves:
                curves[glass]=film_reflectance(cosines,1.,glass,nm,film_nm)
            tables[i]=curves[glass]
    media.flags.writeable=tables.flags.writeable=False
    return media,tables


def layer(shape,source,*,count=98304,bands=9,fstop=11.,blades=7,rotation=12.,
          film_nm=100.,strata=1,intervals=2048,simd=True,pairs=PAIRS):
    """Integrate nonnegative radiance over the sensor, before the outer 7 px blur."""
    mode=simd_mode(simd)
    h,w=shape
    if np.iscomplexobj(source):
        raise ValueError('Source coordinates must be real')
    source=np.asarray(source,dtype=np.float64)
    if (not all(isinstance(v,int) for v in (h,w,count,bands,blades,strata,intervals))
        or min(h,w)<1 or h*w>=2**30 or not 1<=count<=2**23 or not 1<=bands<=128
        or not 3<=blades<=128 or not 0<fstop<=1000 or not 0<=film_nm<=1000
        or not 1<=strata<=bands or count%strata or not 1<=intervals<=65536
        or not np.isfinite(rotation) or np.shape(source)!=(2,) or not np.isfinite(source).all()):
        raise ValueError('Unsupported bundle configuration')
    scale=w/36.
    slope=(source-[w/2,h/2])/(scale*FOCAL)
    if np.max(np.abs(slope))>np.sqrt(np.finfo(float).max/2):
        raise ValueError('Cannot normalize the source direction')
    projected=(1+np.dot(slope,slope))**-.5
    direction=np.array([*slope,1.],dtype='d')/np.sqrt(1+np.dot(slope,slope))
    stop=FOCAL*STOP_SCALE/(2*fstop)*np.sqrt(np.pi/(blades*np.tan(np.pi/blades)))
    outer=stop/np.cos(np.pi/blades)
    a=np.arange(blades)*2*np.pi/blades+np.deg2rad(rotation)
    normals=np.ascontiguousarray(np.stack([np.cos(a),np.sin(a)],axis=1),dtype='d')
    geom=np.array([s[:3] for s in SURFACES],dtype='d')
    nodes=tree(tuple(pairs))
    total=np.zeros((h,w,3))
    norm=np.zeros(3)
    wavelengths=np.linspace(400,720,bands) if bands>1 else [550.]
    pupil=samples(count)
    subsets=[tuple(np.ascontiguousarray(axis[k::strata],dtype='d') for axis in pupil)
             for k in range(strata)]
    image=np.zeros((h,w))
    lit=np.empty((h,w),np.int32)
    for band,nm in enumerate(wavelengths):
        x,y=subsets[band%strata]
        rgb=np.exp(-.5*((nm-np.array([610,545,475]))/49)**2)
        media,tables=materials(nm,film_nm,intervals)
        status=library().trace_sparse(image.ctypes.data,lit.ctypes.data,total.ctypes.data,
            rgb.ctypes.data,w,h,x.ctypes.data,y.ctypes.data,len(x),
            direction.ctypes.data,nodes.ctypes.data,len(nodes),geom.ctypes.data,media.ctypes.data,
            tables.ctypes.data,intervals,normals.ctypes.data,blades,stop,outer,scale,SENSOR,mode)
        if status:
            raise RuntimeError(f'Bundle tracer failed ({status})')
        norm+=rgb
    area_ratio=(SURFACES[0][2]*2*fstop/FOCAL)**2
    total*=area_ratio*projected/((count//strata)*norm)
    return cv.GaussianBlur(total.astype('f'),(0,0),1.35*w/960,borderType=cv.BORDER_CONSTANT)


def key(job,strata=1,simd=True):
    from canal import camera,H,W
    i,latitude,film=job
    image=layer((H,W),camera(i,latitude)[2],film_nm=film,strata=strata,simd=simd)
    return cv.GaussianBlur(image,(0,0),7,borderType=cv.BORDER_CONSTANT)
