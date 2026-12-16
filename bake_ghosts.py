"""Precompute deterministic ghost-only linear RGB passes for daylight.py."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import json

import cv2 as cv
import numpy as np

from lens import ghost_layer


def bake(job):
    settings,folder,i = job
    cv.setNumThreads(1)
    file = folder / f'{i:04d}.npy'
    if file.exists():
        return i
    options = settings.copy()
    t = i/(options.pop('frames')-1)
    w,h = options.pop('width'),options.pop('height')
    pos = np.array([options.pop('x')*w,options.pop('y')*h])+w/960*np.array([-120*t,-39*t])
    image = ghost_layer((h,w),pos,**options)
    if not np.isfinite(image).all():
        raise ArithmeticError('Non-finite irradiance')
    tmp = file.with_suffix('.part')
    with tmp.open('wb') as stream:
        np.save(stream,image)
    tmp.replace(file)
    return i


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--stride',type=int,default=1)
    for name,value in dict(width=960,height=540,frames=150,count=262144,bands=33,
                           blades=7,rotation=12.,fstop=11.,x=.095,y=.02,coating=.65).items():
        parser.add_argument('--'+name,type=type(value),default=value)
    settings = vars(parser.parse_args())
    workers,stride,folder = [settings.pop(k) for k in ('workers','stride','folder')]
    if not (3<=settings['blades']<=22 and 0<=settings['coating']<=1
            and settings['fstop']>0 and min(settings['width'],settings['height'])>0
            and all(np.isfinite(v) for v in settings.values())):
        parser.error('Invalid optical configuration')
    if min(stride,workers,settings['frames']-1,settings['count'],settings['bands'])<1:
        parser.error('Invalid sampling configuration')
    folder.mkdir(parents=True,exist_ok=True)
    config = folder/'lens.json'
    if not config.exists() and any(folder.iterdir()):
        parser.error('Cache must start in an empty directory')
    if config.exists() and json.loads(config.read_text()) != settings:
        parser.error('Use a separate output directory for different optics')
    config.write_text(json.dumps(settings,indent=2))
    last = settings['frames']-1
    order = sorted(set(range(0,last,stride))|{last})
    # Cover both endpoints early, then refine in time.
    order = list(dict.fromkeys(i for k in (32,16,8,4,2,1) for i in order if i%k==0 or i==last))
    start = perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        for n,i in enumerate(pool.map(bake,((settings,folder,i) for i in order)),1):
            print(f'{n}/{len(order)} frame {i} elapsed {perf_counter()-start:.1f}s',flush=True)
