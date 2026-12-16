"""Compare wavefront lookup grids to 33-band evaluations along moving point paths."""
import argparse
import json
from time import perf_counter

import cv2 as cv
import numpy as np

from field_optics import Wavefront, grid, interpolate
from night_hdr import develop


def study(count=150):
    if count<2:
        raise ValueError('Expected at least two frames')
    cv.setNumThreads(1)
    wave=Wavefront(7,2.,9.,.007)
    h,w=540,960
    f=w/(2*np.tan(np.deg2rad(42)))
    rx,ry=(w-1)/2+128,(h-1)/2+128
    start=perf_counter()
    table=grid(wave,(h,w),f,n=9)
    yield dict(build_ms=(perf_counter()-start)*1000)
    for height in (0.,.15,.30,.45):
        errors={key:[] for key in ('center','3','5','9','direct9')}
        previous={}
        times=[]
        for i,u in enumerate(np.linspace(-.9,.9,count)):
            v=height*np.sqrt(1+u*u)
            t=perf_counter()
            ref=wave.response(float(u),float(v),33)
            times.append(perf_counter()-t)
            image=develop(.015+ref*30000,1.).astype(np.int16)
            for key,values in errors.items():
                if key=='center':
                    estimate=table[4,4]
                elif key=='direct9':
                    estimate=wave.response(float(u),float(v),9)
                else:
                    step=8//(int(key)-1)
                    estimate=interpolate(table[::step,::step],.5+.5*u*f/rx,.5+.5*v*f/ry)
                e=develop(.015+estimate*30000,1.)-image
                delta=np.abs(e-previous[key]).mean() if i else 0.
                previous[key]=e
                values.append([np.abs(estimate-ref).sum()/ref.sum(),
                               np.abs(e).mean(),np.abs(e).max(),delta])
        row=dict(height=height,frames=count,reference_ms=np.mean(times)*1000)
        for key,values in errors.items():
            relative,mae,peak,delta=np.array(values).T
            row[key]=dict(relative_l1=relative.mean(),mae=mae.mean(),
                          max=peak.max(),delta_mae=delta[1:].mean())
        yield row


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--frames',type=int,default=150)
    args=parser.parse_args()
    for row in study(args.frames):
        print(json.dumps(row),flush=True)
