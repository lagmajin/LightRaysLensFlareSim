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


PACKED_SHAPE=(N,H,W,3)


def convert(source,path,threads=3):
    data=np.load(source,mmap_mode='r',allow_pickle=False)
    if data.shape!=SHAPE or data.dtype!=np.float32:
        raise ValueError('Expected original float response')
    engine=Fused(np.zeros((1,1,3),'f'),threads)
    with open(path,'xb') as f:
        np.lib.format.write_array_header_1_0(f,dict(descr=np.dtype('uint32').str,
                                                  fortran_order=False,shape=PACKED_SHAPE))
        for planes in data:
            f.write(engine.pack(planes))


def bake(hdr,path,output,cache=None,gain=10.,scatter=.004,threads=3,capture=None,compact=False):
    settings=argparse.Namespace(hdr=hdr,output=output,fast=True,transport=True,
        key_step=6,scatter=scatter,gain=gain,shutter=90,samples=4,seed=881,
        fusion='full',threads=threads,compare_surface=False,dirt=0,scratches=0,
        cache=cache,**dict.fromkeys(EFFECTS,0.))
    if Path(output).exists():
        raise FileExistsError(output)
    # Stream the NPY header + contiguous frames. A short write fails np.load.
    with open(path,'xb') as f:
        engine=Fused(np.zeros((1,1,3),'f'),threads) if compact else None
        np.lib.format.write_array_header_1_0(f,dict(descr=np.dtype('uint32' if compact else 'f').str,
                                                  fortran_order=False,shape=PACKED_SHAPE if compact else SHAPE))
        render(settings,capture=capture,basis=lambda i,planes:f.write(engine.pack(planes) if compact else planes))


def replay(path,output,gain,scatter,threads=3,capture=None,preset='medium',simd='auto'):
    start=perf_counter()
    data=np.load(path,mmap_mode='r',allow_pickle=False)
    packed=data.shape==PACKED_SHAPE and data.dtype==np.uint32
    original=data.shape==SHAPE and data.dtype==np.float32
    if not (packed or original) or not data.flags.c_contiguous:
        raise ValueError('Incompatible response file')
    use_vector=simd=='avx2' or (simd=='auto' and original)
    engine=Fused(np.zeros((1,1,3),'f'),threads,simd=use_vector)
    decode=engine.packed_decoder(gain,scatter) if packed else None
    cmd=['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24',
         '-s',f'{W}x{H}','-r','30','-i','-','-c:v','libx264','-preset',preset,'-crf','14',
         '-pix_fmt','yuv420p','-movflags','+faststart',output]
    compute=0.
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
        for planes in data:
            t=perf_counter()
            rgb=decode(planes) if packed else engine.develop(planes,gain,scatter)
            compute+=perf_counter()-t
            if capture is not None:
                capture(rgb)
            p.stdin.write(rgb)
        p.stdin.close()
        if p.wait():
            raise RuntimeError('Encoding failed')
    print(json.dumps(dict(total_s=perf_counter()-start,develop_s=compute,avx2=engine.simd)))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',help='Fixed 150-frame response in NPY format')
    p.add_argument('output')
    action=p.add_mutually_exclusive_group()
    action.add_argument('--convert',action='store_true',help='Convert float response to compact NPY')
    action.add_argument('--bake',metavar='HDR',help='Create a new response from this HDR')
    p.add_argument('--compact',action='store_true',help='Bake a lossy 32-bit response')
    p.add_argument('--simd',choices=['auto','scalar','avx2'],default='auto',
                   help='Replay only. Auto selects AVX2 for float32 on supported CPUs')
    p.add_argument('--preset',choices=['medium','veryfast','ultrafast'],default='medium',help='H.264 preset for replay')
    p.add_argument('--cache')
    p.add_argument('--gain',type=float,default=10.)
    p.add_argument('--scatter',type=float,default=.004)
    p.add_argument('--threads',type=int,default=3)
    a=p.parse_args()
    if not (0<=a.gain<=10000 and 0<=a.scatter<=1 and 1<=a.threads<=64):
        p.error('Invalid gain, scatter or thread count')
    if (a.bake or a.convert) and a.simd!='auto':
        p.error('--simd applies to replay only')
    if a.bake and a.preset!='medium':
        p.error('--preset applies to replay only')
    if a.compact and not a.bake:
        p.error('--compact is only used with --bake, replay detects the format')
    if a.convert:
        convert(a.path,a.output,a.threads)
    elif a.bake:
        bake(a.bake,a.path,a.output,a.cache,a.gain,a.scatter,a.threads,compact=a.compact)
    else:
        replay(a.path,a.output,a.gain,a.scatter,a.threads,preset=a.preset,simd=a.simd)
