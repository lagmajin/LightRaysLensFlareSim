"""Check mechanical light loss and first pupil moment against circular segments."""
import json

import numpy as np
from pupil_render import RayScene, pupil


def overlap(d):
    """Unit disk intersected with radius 1.12 at distance d. Return flux and centroid."""
    d=np.asarray(d,dtype=float)
    if not np.all(np.isfinite(d)&(d>=0)):
        raise ValueError('Expected finite nonnegative pupil separation')
    r=1.12
    partial=(d>r-1)&(d<r+1)
    distance=np.where(partial,d,1.)
    a=(1-r*r+distance**2)/(2*distance)
    b=distance-a
    h=np.sqrt(np.maximum(0.,1-a*a))
    left=np.arccos(np.clip(a,-1,1))-a*h
    right=r*r*np.arccos(np.clip(b/r,-1,1))-b*h
    area=left+right
    center=np.divide(distance*right,area,out=np.zeros_like(d),where=area>0)
    return (np.where(partial,area/np.pi,np.where(d<=r-1,1.,0.)),
            np.where(partial,center,0.))


def measure(w=960,h=540,clips=(.42,.62,.88,1.),counts=(512,1024,4096,16384,65536)):
    # Linear ramps reproduce the first raw moments under bilinear sampling.
    # Center the coordinates to reduce float cancellation near the image center.
    pad=32
    y,x=np.mgrid[:h+2*pad,:w+2*pad]
    bg=np.stack([np.ones_like(x),x-pad-(w-1)/2,y-pad-(h-1)/2],axis=-1)
    scene=RayScene.layered(bg,np.zeros((*bg.shape[:2],4),'f'),pad)
    x,y=bg[pad:-pad,pad:-pad,1:].transpose(2,0,1)
    length=np.hypot(x,y)
    for clip in clips:
        flux,center=overlap(2*clip*length/w)
        weight=np.divide(30*center,length,out=np.zeros_like(length),where=length>0)
        for count in counts:
            points=pupil(count)
            rays=np.column_stack((points,30*points,np.zeros_like(points)))
            light,mx,my=scene.integrate(rays,w/2,clip,threads=1,vignette=True).astype(float).transpose(2,0,1)
            if np.any(light<=0):
                raise ValueError('Empty pupil in field test')
            shift=np.hypot(mx/light-x-weight*x,my/light-y-weight*y)
            error=np.abs(light-flux)
            yield dict(clip=clip,count=count,corner_flux=float(flux[0,0]),
                       corner_shift_px=float(30*center[0,0]),
                       flux_max=error.max(),flux_mean=error.mean(),
                       shift_px_max=shift.max(),shift_px_mean=shift.mean())


if __name__=='__main__':
    for row in measure():
        print(json.dumps(row),flush=True)
