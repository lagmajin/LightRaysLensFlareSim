"""Native integrator for arbitrary ray offsets from pupil_rays."""
import ctypes as ct
import os
from copy import copy
from functools import lru_cache
from pathlib import Path

import numpy as np

from pupil_rays import pupil, Prescription
from rack_focus import NEAR,FAR


@lru_cache(maxsize=1)
def _plane():
    fn=ct.CDLL(str(Path(__file__).with_name('pupil_native.so'))).pupil_integrate
    fn.restype=ct.c_int
    fn.argtypes=([ct.c_void_p]*3+[ct.c_int]*4+[ct.c_double]*2+
                 [ct.c_void_p,ct.c_int,ct.c_double,ct.c_int,ct.c_int,ct.c_void_p])
    return fn


class RayScene:
    def __init__(self,background,post,pad):
        if (not isinstance(pad,int) or pad<2 or background.ndim!=3 or post.ndim!=3
                or background.shape[0]!=post.shape[0] or background.shape[2]!=3
                or post.shape[2]!=3 or post.shape[1]<5 or min(background.shape[:2])<=2*pad):
            raise ValueError('Expected padded RGB background and a post with three guard columns')
        self.bg=np.ascontiguousarray(background.transpose(2,0,1),'f')
        self.fg=np.ascontiguousarray(post.transpose(2,0,1),'f')
        self.pad=pad
        self.alpha=None

    @classmethod
    def layered(cls,background,rgba,pad):
        """Use a padded foreground with linear straight RGB and coverage in [0,1]."""
        if (rgba.shape!=(*background.shape[:2],4) or not np.isfinite(rgba).all()
                or np.min(rgba)<0 or np.max(rgba[:,:,3])>1):
            raise ValueError('Expected finite nonnegative foreground and alpha in [0,1]')
        alpha=np.ascontiguousarray(rgba[:,:,3],'f')
        scene=cls(background,rgba[:,:,:3]*alpha[:,:,None],pad)
        scene.alpha=alpha
        return scene

    def split(self,threshold):
        """Split linear premultiplied radiance. Both passes keep the full occluder."""
        if self.alpha is None or not 0<threshold<np.inf:
            raise ValueError('Expected an RGBA scene and positive radiance threshold')
        low,high=copy(self),copy(self)
        low.bg=np.minimum(self.bg,np.float32(threshold))
        low.fg=np.minimum(self.fg,np.float32(threshold))
        high.bg=self.bg-low.bg
        high.fg=self.fg-low.fg
        return low,high

    def integrate(self,table,center,clip=.62,threads=3,vectorize=True,sparse=False,vignette=False):
        rays=np.ascontiguousarray(table,'d')
        if rays.ndim==2:
            rays=rays[None,:,:]
        if (rays.ndim!=3 or len(rays) not in (1,3) or rays.shape[2]!=6
                or not 1<=rays.shape[1]<=1048576):
            raise ValueError('Expected a shared table or RGB tables of six coordinates per ray')
        h,w=self.bg.shape[1]-2*self.pad,self.bg.shape[2]-2*self.pad
        out=np.empty((3,h,w),'f')
        if sparse and self.alpha is None:
            raise ValueError('Sparse traversal expects an RGBA foreground')
        flags=int(bool(vectorize))+2*int(bool(sparse))+4*int(bool(vignette))
        if vectorize and os.getenv('LUMA_EXPERIMENTAL_AVX512')=='1':
            flags|=8
        alpha=self.alpha.ctypes.data if self.alpha is not None else None
        for c in range(3):
            table_c=rays[c if len(rays)==3 else 0]
            code=_plane()(self.bg[c].ctypes.data,self.fg[c].ctypes.data,out[c].ctypes.data,
                          w,h,self.pad,self.fg.shape[2]-3,center,-(center-w/2)*NEAR/FAR,
                          table_c.ctypes.data,len(table_c),clip,threads,flags,alpha)
            if code==5:
                raise RuntimeError('Experimental AVX-512 unavailable on this CPU or compiler')
            if code:
                raise ValueError(f'Invalid ray geometry or empty pupil ({code})')
        return out.transpose(1,2,0).copy()

    def linear(self,focus,center,lens=Prescription(),count=2048,blades=0,rotation=12.,
               fstop=1.2,clip=.62,threads=3,vectorize=True,sparse=False,vignette=False):
        points=pupil(count,blades,rotation)
        channels=(0,1,2) if lens.axial else (1,)
        rays=np.stack([np.column_stack((points,*lens.rays(points,focus,fstop,c)))
                       for c in channels])
        return self.integrate(rays,center,clip,threads,vectorize,sparse,vignette)
