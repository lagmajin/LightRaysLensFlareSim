"""Validate all 150 linear ghost layers on three independent solar latitudes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

import bundle_trace
from spectral_filter import restore
from sunlight import N,key,separate

OFFSETS=(-7,0,7)


def generate(job):
    directory,i,latitude=job
    params=(i,latitude,100.)
    np.save(directory/f'ref-{i}.npy',key(params))
    for s in (3,4):
        np.save(directory/f's{s}-{i}.npy',bundle_trace.key(params,s))


def evaluate(directory):
    stats={f's{s}-{m}':dict(error=0.,step=0.,worst=0.,peak=0.)
           for s in (3,4) for m in ('none','linear','neural')}
    previous={}
    energy=0.
    for i in range(N):
        ref=np.load(directory/f'ref-{i}.npy')
        power=float(np.sum(ref*ref,dtype=float))
        energy+=power
        for s in (3,4):
            raw=np.load(directory/f's{s}-{i}.npy')
            for method in ('none','linear','neural'):
                tag=f's{s}-{method}'
                row=stats[tag]
                diff=restore(raw,s,method)-ref
                err=float(np.sum(diff**2,dtype=float))
                row['error']+=err
                row['worst']=max(row['worst'],err/power)
                row['peak']=max(row['peak'],float(abs(diff).max()))
                if i:
                    row['step']+=float(np.sum((diff-previous[tag])**2,dtype=float))
                previous[tag]=diff
    return {k:dict(rel_l2=(r['error']/energy)**.5,step_over_signal=(r['step']/energy)**.5,
                   worst_frame_rel_l2=r['worst']**.5,max_abs=r['peak']) for k,r in stats.items()}


def measure(hdr):
    _,_,lat,_=separate(cv.imread(hdr,cv.IMREAD_UNCHANGED)[:,:,::-1])
    results={}
    with ProcessPoolExecutor(4) as pool:
        for offset in OFFSETS:
            with TemporaryDirectory() as tmp:
                folder=Path(tmp)
                latitude=lat+np.deg2rad(offset)
                list(pool.map(generate,[(folder,i,latitude) for i in range(N)]))
                results[offset]=evaluate(folder)
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('hdr')
    print(json.dumps(measure(**vars(p.parse_args())),indent=2))
