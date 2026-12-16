"""Deterministic lens contamination in pupil and defocused surface coordinates."""
import cv2 as cv
import numpy as np


def masks(shape,seed):
    h,w=shape
    scale=w/960
    dirt,scratches=np.random.SeedSequence(seed).spawn(2)
    rng=np.random.default_rng(dirt)
    dust=np.zeros(shape,'f')
    for _ in range(660):
        x,y=rng.integers([w,h])
        radius=max(1,round(scale*(1+14*rng.random()**4)))
        cv.circle(dust,(x,y),radius,float(rng.uniform(.1,1)),-1)
    dust=cv.GaussianBlur(dust,(0,0),2.1*scale)
    smears=cv.resize(rng.random((13,22),dtype=np.float32),(w,h),interpolation=cv.INTER_CUBIC)
    dust=np.clip(dust+.32*smears**2,0,1)
    rng=np.random.default_rng(scratches)
    marks=np.zeros(shape,'f')
    for _ in range(260):
        center=rng.integers([w,h])
        angle=rng.normal(-.66,.11) if rng.random()<.72 else rng.uniform(0,np.pi)
        offset=np.array([np.cos(angle),np.sin(angle)])*scale*rng.uniform(7,83)
        cv.line(marks,tuple(np.int32(center-offset)),tuple(np.int32(center+offset)),
                float(rng.uniform(.15,1)),max(1,round(scale)))
    return dust,cv.GaussianBlur(marks,(0,0),max(.35,.75*scale))


def pupil_mask(dirt,scratches,seed):
    dust,marks=masks((320,320),seed)
    return (1-.88*dirt*dust)*(1-.95*scratches*marks)


def surface(shape,dirt,scratches,seed):
    dust,marks=masks(shape,seed)
    return dirt*(.018+.52*dust)+scratches*1.35*marks


def light_surface(plate,texture,source,flux,grid):
    x,y=grid
    # A fixed front element illuminated by a moving bright source.
    r2=((x-source[0])**2+(y-source[1])**2)/(plate.shape[1]*.24)**2
    field=texture/(1+r2)**2
    plate+=field[:,:,None]*(flux/800000).astype('f')
