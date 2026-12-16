"""Experimental first-order ghost paths, compared with nonlinear lens.trace."""
from functools import lru_cache
import json

import numpy as np

from benchmark_transport import timed
from lens import (FOCAL,PAIRS,SENSOR,STOP_SCALE,SURFACES,film_reflectance,
                  indices,samples,steps,trace)


@lru_cache(maxsize=256)
def path_matrix(pair,nm,film):
    # State is a linear combination of entrance height and incoming slope.
    height=np.array([1.,0.])
    slope=np.array([0.,1.])
    z=0.
    forward=True
    media=indices(nm)
    power=1.
    clips=[]
    for i,reflect in steps(pair):
        vertex,r,limit,_=SURFACES[i]
        height=height+(vertex-z)*slope
        z=vertex
        clips.append((*height,limit,bool(r)))
        if not r:
            continue
        ni,nt=media[i:i+2] if forward else media[i:i+2][::-1]
        R=float(film_reflectance(1.,ni,nt,nm,film))
        if reflect:
            slope=-slope-2*height/r
            power*=R
            forward=not forward
        else:
            slope=(ni/nt)*slope+(ni/nt-1)*height/r
            power*=1-R
    return tuple(clips),tuple(height+(SENSOR-z)*slope),power


def linear_trace(field,pair,nm,count,fstop,blades,rotation,film):
    clips,(a,b),power=path_matrix(pair,nm,film)
    x,y=samples(count)
    sx,sy=field
    stop=FOCAL*STOP_SCALE/(2*fstop)*np.sqrt(np.pi/(blades*np.tan(np.pi/blades)))
    # Apply the most restrictive object-space aperture first.
    for u,v,r,glass in sorted(clips,key=lambda c:(c[2] if c[3] else stop)/max(abs(c[0]),1e-12)):
        h,k=u*x+v*sx,u*y+v*sy
        keep=h*h+k*k<=r*r
        if not glass:
            step=2*np.pi/blades
            angle=(np.arctan2(k,h)-np.deg2rad(rotation)+step/2)%step-step/2
            keep &= np.hypot(h,k)*np.cos(angle)<=stop
        x,y=x[keep],y[keep]
        if not x.size:
            break
    return a*x+b*sx,a*y+b*sy,np.full(x.shape,power)


def measure(field):
    def run(linear):
        result=[]
        cache={}
        for pair in PAIRS:
            args=(field,pair,550,98304,11,7,12)
            if linear:
                result.append(linear_trace(*args,100))
            else:
                result.append(trace(*args,.65,film_nm=100,_cache=cache))
        return result
    ref,full_ms=timed(lambda:run(False))
    est,linear_ms=timed(lambda:run(True))
    shifts=[]
    power_diff=total=0.
    lost=0
    for (x,y,p),(u,v,q) in zip(ref,est):
        power_diff+=abs(p.sum()-q.sum())
        total+=p.sum()
        if len(p) and len(q):
            dx=np.average(x,weights=p)-np.mean(u)
            dy=np.average(y,weights=p)-np.mean(v)
            shifts.append(float(np.hypot(dx,dy)*960/36))
        elif bool(len(p))!=bool(len(q)):
            lost+=1
    return dict(field=field,full_ms=full_ms,linear_ms=linear_ms,
                unmatched=lost,max_centroid_px=max(shifts,default=None),
                relative_path_power_l1=float(power_diff/total))


if __name__=='__main__':
    print(json.dumps([measure(field) for field in [(0.,0.),(.08,.04),(.25,-.1)]],indent=2))
