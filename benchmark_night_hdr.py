"""Measure shutter integration error against independent linear subframe renders."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from night_hdr import SHOTS, Lens, Panorama, develop, integrate, optics, pose


def compare(path,arc,frames=150,reference=32,shape=(540,960)):
    cv.setNumThreads(1)
    name=path.stem
    yaw,pitch,exposure=SHOTS[name]
    if frames<2 or reference<1:
        raise ValueError('Expected at least two frames and one reference sample')
    if not path.exists():
        path=path.with_name(name+'_2k.hdr')
    image=cv.imread(str(path),cv.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f'Cannot read {path}')
    pano=Panorama(image[:,:,::-1],shape)
    kernel=optics()
    lens=Lens(shape,kernel)
    fast=Lens(shape,kernel,np.float32)
    def samples(index,n):
        return [pose((yaw,pitch),(index+offset)/(frames-1),arc)
                for offset in ((np.arange(n)+.5)/n-.5)*.5]
    def independent(poses):
        # No reuse between subframes in this reference.
        total=np.zeros((*shape,3),np.float64)
        for yaw,pitch in poses:
            total+=pano.background(yaw,pitch)
            total+=lens.apply(pano.lights(yaw,pitch,lens.pad))
        return total/len(poses)
    rows={k:[] for k in ('reference','1','2','4','8','float32-4','commuted')}
    previous={}
    for index in range(frames):
        t=perf_counter()
        poses=samples(index,reference)
        target=develop(independent(poses),exposure).astype(np.int16)
        rows['reference'].append(perf_counter()-t)
        for key in list(rows)[1:]:
            n=reference if key=='commuted' else int(key.split('-')[-1])
            selected=fast if key.startswith('float') else lens
            t=perf_counter()
            test=develop(integrate(pano,selected,samples(index,n)),exposure)
            elapsed=perf_counter()-t
            e=test-target
            temporal=np.abs(e-previous[key]).mean() if index else 0.
            previous[key]=e
            delta=np.abs(e)
            rows[key].append([elapsed,delta.mean(),delta.max(),(delta>1).mean(),temporal])
    result={'source':name,'arc':arc,'frames':frames,'reference_samples':reference,
            'shape':shape,'reference_ms':1000*np.mean(rows.pop('reference'))}
    for key,values in rows.items():
        seconds,err,peak,fraction,temporal=np.array(values).T
        result[key]=dict(ms=1000*seconds.mean(),mae=err.mean(),max=peak.max(),
                         above_one=fraction.mean(),delta_mae=temporal[1:].mean())
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--frames',type=int,default=150)
    parser.add_argument('--reference',type=int,default=32)
    parser.add_argument('--arcs',type=float,nargs='+',default=[24.,72.])
    parser.add_argument('--shots',choices=SHOTS,nargs='+',default=list(SHOTS))
    args=parser.parse_args()
    for arc in args.arcs:
        for name in args.shots:
            row=compare(args.folder/(name+'.hdr'),arc,args.frames,args.reference)
            print(json.dumps(row),flush=True)
