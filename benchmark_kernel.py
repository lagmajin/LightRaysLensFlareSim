"""Single-worker timing and equal-count controls for the native optical kernel."""
import argparse
import json
from statistics import median
from time import perf_counter

import cv2 as cv
import numpy as np

import bundle_trace
from canal import camera,key,H,W
from lens import film_reflectance,indices
from sunlight import separate


def reflectance_error(intervals=2048):
    cosines=np.linspace(0,1,intervals*32+1)
    worst=reverse=0.
    for nm in np.linspace(400,720,9):
        for glass in set(indices(nm))-{1.}:
            values=film_reflectance(cosines,1.,glass,nm,100.)
            lut=values[::32]
            back=np.sqrt(1-(1-cosines*cosines)/glass**2)
            backward=film_reflectance(back,glass,1.,nm,100.)
            approx=np.interp(cosines,cosines[::32],lut)
            worst=max(worst,float(np.max(abs(values-approx))))
            reverse=max(reverse,float(np.max(abs(values-backward))))
    return dict(steps=intervals,max_abs_sampled=worst,reverse_difference=reverse)


def measure(hdr):
    _,_,lat,_=separate(cv.imread(hdr,cv.IMREAD_UNCHANGED)[:,:,::-1])
    jobs=[(i,lat,100.) for i in (0,42,78,120,149)]
    def uniform(job,count):
        pos=camera(*job[:2])[2]
        image=bundle_trace.layer((H,W),pos,count=count,film_nm=job[2])
        return cv.GaussianBlur(image,(0,0),7,borderType=cv.BORDER_CONSTANT)
    methods=dict(numpy=key,portable=lambda job:bundle_trace.key(job,simd=False),
                 native=bundle_trace.key,uniform3=lambda job:uniform(job,32768),
                 split3=lambda job:bundle_trace.key(job,3),
                 uniform4=lambda job:uniform(job,24576),
                 split4=lambda job:bundle_trace.key(job,4))
    ref=[key(j) for j in jobs]
    denom=sum(np.sum(x*x,dtype=float) for x in ref)
    results={k:dict(seconds=[]) for k in methods}
    for trial in range(3):
        for name in (list(methods) if trial%2==0 else list(reversed(methods))):
            fn=methods[name]
            start=perf_counter()
            frames=[fn(j) for j in jobs]
            elapsed=perf_counter()-start
            row=results[name]
            row['seconds'].append(elapsed)
            row['rel_l2']=float(np.sqrt(sum(np.sum((a-b)**2,dtype=float)
                                               for a,b in zip(frames,ref))/denom))
    for row in results.values():
        row['median_s']=median(row['seconds'])
    return dict(avx2=bool(bundle_trace.library().bundle_avx2()),
                frames=[j[0] for j in jobs],film=reflectance_error(),results=results)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('hdr')
    print(json.dumps(measure(p.parse_args().hdr),indent=2))
