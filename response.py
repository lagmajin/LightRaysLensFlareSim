"""Precompose a fixed shot once for fast gain and scatter adjustments."""
import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from fused import Fused
from sunlight import EFFECTS,H,N,W,render

SHAPE=(N,3,H,W,3)


def bake(hdr,path,output,cache=None,gain=10.,scatter=.004,threads=3,capture=None):
    settings=argparse.Namespace(hdr=hdr,output=output,fast=True,transport=True,
        key_step=6,scatter=scatter,gain=gain,shutter=90,samples=4,seed=881,
        fusion='full',threads=threads,compare_surface=False,dirt=0,scratches=0,
        cache=cache,**dict.fromkeys(EFFECTS,0.))
    if Path(output).exists():
        raise FileExistsError(output)
    # Stream the NPY header + contiguous frames. A short write fails np.load.
    with open(path,'xb') as f:
        np.lib.format.write_array_header_1_0(f,dict(descr=np.dtype('f').str,
                                                  fortran_order=False,shape=SHAPE))
        render(settings,capture=capture,basis=lambda i,planes:f.write(planes))


def replay(path,output,gain,scatter,threads=3,capture=None):
    start=perf_counter()
    data=np.load(path,mmap_mode='r',allow_pickle=False)
    if data.shape!=SHAPE or data.dtype!=np.float32 or not data.flags.c_contiguous:
        raise ValueError('Incompatible response file')
    engine=Fused(np.zeros((1,1,3),'f'),threads)
    cmd=['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24',
         '-s',f'{W}x{H}','-r','30','-i','-','-c:v','libx264','-crf','14',
         '-pix_fmt','yuv420p','-movflags','+faststart',output]
    compute=0.
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
        for planes in data:
            t=perf_counter()
            rgb=engine.develop(planes,gain,scatter)
            compute+=perf_counter()-t
            if capture is not None:
                capture(rgb)
            p.stdin.write(rgb)
        p.stdin.close()
        if p.wait():
            raise RuntimeError('Encoding failed')
    print(json.dumps(dict(total_s=perf_counter()-start,develop_s=compute)))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',help='Fixed 150-frame response in NPY format')
    p.add_argument('output')
    p.add_argument('--bake',metavar='HDR',help='Create a new response from this HDR')
    p.add_argument('--cache')
    p.add_argument('--gain',type=float,default=10.)
    p.add_argument('--scatter',type=float,default=.004)
    p.add_argument('--threads',type=int,default=3)
    a=p.parse_args()
    if not (0<=a.gain<=10000 and 0<=a.scatter<=1 and 1<=a.threads<=64):
        p.error('Invalid gain, scatter or thread count')
    if a.bake:
        bake(a.bake,a.path,a.output,a.cache,a.gain,a.scatter,a.threads)
    else:
        replay(a.path,a.output,a.gain,a.scatter,a.threads)
