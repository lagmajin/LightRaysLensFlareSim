"""Parallel exposure and background evaluation for precompiled optical paths."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
import subprocess
from time import perf_counter

import cv2 as cv
import numpy as np

from canal import F,H,N,W,camera,display
from daylight import diffraction
from fused import Fused,nodes
from key_window import KeyWindow
from optical_path import OpticalPath
from sunlight import separate,disc,halo,shade_halo,integrate_core
from transport import RayBundle


def render(hdr,model,output,gain=10.,scatter=.004,shutter=90.,projection_mode="full",capture=None,preset="medium"):
    start=perf_counter()
    if not (0<=gain<=10000 and 0<=scatter<=1 and 0<=shutter<=360):
        raise ValueError('Invalid gain, scatter or shutter')
    sky,(_,sx),latitude,directions=separate(cv.imread(hdr,-1)[:,:,::-1])
    h,w=sky.shape[:2]
    path=OpticalPath(model,latitude)
    if projection_mode not in ('reference','full','pair'):
        raise ValueError('Unknown projection mode')
    engine=None if projection_mode=='reference' else Fused(sky,1)
    if engine is None:
        y,x=np.mgrid[:H,:W].astype('f')
        grid=cv.convertMaps(x/4,y/4,cv.CV_16SC2)
    kernel=diffraction(rotation=12)
    wings=halo()[:,:,0].copy()
    gy,gx=np.mgrid[:H+1:4,:W+1:4].astype('f')
    u,v=(gx-W/2)/F,(H/2-gy)/F
    offsets=((np.arange(4)+.5)/4-.5)*shutter/360

    @lru_cache(maxsize=3)
    def projection(group):
        return RayBundle(u,v,camera(group*8+3.5,latitude)[1])

    def expose(i):
        acc=np.zeros((H,W,3),'f')
        weights={}
        exposures={}
        bundle=projection(i//8)
        for offset in offsets:
            t=i+offset
            yaw,pitch,source,_=camera(t,latitude)
            if engine is None:
                lon,lat=bundle.angles(yaw,pitch)
                mx=cv.remap((sx+lon*w/(2*np.pi)).astype('f'),*grid,cv.INTER_LINEAR)
                my=cv.remap((h*(.5-lat/np.pi)-.5).astype('f'),*grid,cv.INTER_LINEAR)
                plate=cv.remap(sky,mx,my,cv.INTER_LINEAR,borderMode=cv.BORDER_WRAP)
            else:
                plate=acc
            points=disc(directions,yaw,pitch)
            total=points[2].sum(axis=0)
            exposures.setdefault(tuple(np.rint(source).astype(int)),[]).append(points)
            if scatter:
                shade_halo(plate,source,wings,total*scatter)
            if engine is None:
                acc+=plate
            j=min(max(0,int(t//1)),N-2)
            f=np.clip(t-j,0,1)
            for idx,coeff in ((j,1-f),(j+1,f)):
                weights[idx]=weights.get(idx,0)+total*(gain*coeff)
        integrate_core(acc,kernel,exposures,1-scatter)
        if engine is None:
            return acc,weights
        maps=[]
        for offset in nodes(4,shutter) if projection_mode=='pair' else offsets:
            yaw,pitch,_,_=camera(i+offset,latitude)
            lon,lat=bundle.angles(yaw,pitch)
            maps.append((sx+lon*w/(2*np.pi),h*(.5-lat/np.pi)-.5))
        engine.gather(acc,maps,4)
        return acc,weights

    cmd=['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24',
         '-s',f'{W}x{H}','-r','30','-i','-','-c:v','libx264','-preset',preset,'-crf','14',
         '-pix_fmt','yuv420p','-movflags','+faststart',str(output)]
    with ThreadPoolExecutor(3) as pool, ThreadPoolExecutor(1) as decoder:
        frames=KeyWindow(pool,expose,range(N))
        ghosts=KeyWindow(decoder,path.evaluate,range(N))
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
            for i in range(N):
                acc,weights=frames[i]
                for idx,rgb in weights.items():
                    acc+=cv.multiply(ghosts[idx],tuple(map(float,rgb)))
                image=engine.encode(acc,4) if engine else display(acc/4)
                if capture is not None:
                    capture(image)
                proc.stdin.write(image)
        if proc.returncode:
            raise RuntimeError('Encoding failed')
    return dict(seconds=perf_counter()-start,frames=N,projection_mode=projection_mode)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('hdr')
    parser.add_argument('model')
    parser.add_argument('output')
    parser.add_argument('--projection-mode',choices=['reference','full','pair'],default='full')
    parser.add_argument('--preset',choices=['medium','veryfast','ultrafast'],default='medium')
    parser.add_argument('--gain',type=float,default=10.)
    parser.add_argument('--scatter',type=float,default=.004)
    parser.add_argument('--shutter',type=float,default=90.)
    print(json.dumps(render(**vars(parser.parse_args()))))
