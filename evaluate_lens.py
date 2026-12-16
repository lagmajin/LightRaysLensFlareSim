"""Compare ghost-only caches before tone mapping and video compression."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from ghost_cache import GhostCache
from lens import FOCAL, trace


def compare(ref, test, indices):
    """Relative L2 error for irradiance and its first time difference."""
    sum_a = sum_e = sum_da = sum_de = worst = 0.
    worst_index = None
    previous = None
    for i in indices:
        a = ref.at(i).astype(float)
        error = test.at(i)-a
        e = np.sum(error*error)
        norm = np.sum(a*a)
        if not norm:
            raise ValueError('Empty reference frame')
        sum_a += norm
        sum_e += e
        if e/norm>=worst:
            worst, worst_index = e/norm,i
        if previous is not None:
            sum_da += np.sum((a-previous[0])**2)
            sum_de += np.sum((error-previous[1])**2)
        previous = (a,error)
    return dict(frames=len(indices),relative_rms=float(np.sqrt(sum_e/sum_a)),
                peak_relative_rms=float(np.sqrt(worst)),peak_frame=worst_index,
                relative_delta_rms=float(np.sqrt(sum_de/sum_da)) if sum_da else None)


def spot_sweep():
    rows = []
    for fstop in (5.6,11.,16.):
        for field in (0,.1,.2,.3,.4):
            x,y,w = trace((field,0),None,550,65536,fstop,7,12,.65)
            if not len(w):
                raise ValueError('No transmitted rays')
            center = np.average(x,weights=w),np.average(y,weights=w)
            rms = np.sqrt(np.average((x-center[0])**2+(y-center[1])**2,weights=w))
            rows.append(dict(fstop=fstop,slope=field,hits=len(w),rms_mm=float(rms),
                             shift_mm=float(center[0]-FOCAL*field)))
    return rows


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('reference',type=Path)
    p.add_argument('--other',type=Path)
    p.add_argument('--stride',nargs='+',type=int,default=[2,4,8,16])
    p.add_argument('--sigma',type=float,default=5.)
    args = p.parse_args()
    cv.setNumThreads(1)
    settings = json.loads((args.reference/'lens.json').read_text())
    ref = GhostCache(args.reference,settings,sigma=args.sigma)
    if len(ref.keys)!=settings['frames']:
        p.error('The reference must have every frame')
    if args.other:
        other = GhostCache(args.other,{k:v for k,v in settings.items() if k not in ('count','bands')},sigma=args.sigma)
        print(json.dumps(compare(ref,other,other.keys)))
    else:
        for stride in args.stride:
            for method in ('linear','cubic'):
                test = GhostCache(args.reference,settings,stride,args.sigma,method)
                result = compare(ref,test,ref.keys)
                print(json.dumps(dict(stride=stride,method=method,keys=len(test.keys),**result)),flush=True)
