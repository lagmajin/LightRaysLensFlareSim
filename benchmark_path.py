"""Cold compilation, held-out field accuracy and 150-frame render timings."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import io
import sys
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2 as cv
import numpy as np

from benchmark_loss import signed_errors
from benchmark_sequence import compare
from optical_path import OpticalPath,compile_path,direct
import render_path
import sunlight as s


def fields(model,latitude):
    path=OpticalPath(model,latitude)
    indices=[i for i in range(s.N) if i not in path.nodes]
    error=power=0.
    ratios=[]
    with ProcessPoolExecutor(4) as pool:
        for i,x in zip(indices,pool.map(direct,[(i,latitude) for i in indices])):
            d=path.evaluate(i)-x
            e=np.sum(d*d,dtype=float)
            p=np.sum(x*x,dtype=float)
            error+=e
            power+=p
            ratios.append(float(np.sqrt(e/p)))
    return dict(held_out=len(indices),relative_l2=float(np.sqrt(error/power)),
                worst=max(ratios),worst_frame=indices[int(np.argmax(ratios))])


def measure(hdr,root):
    latitude=s.separate(cv.imread(hdr,-1)[:,:,::-1])[2]
    model=root/'model.npz'
    stats=dict(compile=compile_path(latitude,model))
    stats['field']=fields(model,latitude)
    for trial in range(3):
        order=['ref','reference','full','pair']
        if trial==1:
            order.reverse()
        elif trial==2:
            order=order[2:]+order[:2]
        for tag in order:
            output=str(root/f'{tag}-{trial}.mp4')
            raw=root/f'check-{tag}.mp4.rgb'
            with raw.open('wb') as f:
                start=perf_counter()
                if tag=='ref':
                    args=argparse.Namespace(hdr=hdr,output=output,fast=True,transport=True,
                        key_step=1,scatter=.004,gain=10,shutter=90,samples=4,seed=881,
                        tracer='split3',stream_keys=True,spectral_filter='neural',
                        fusion='off',compare_surface=False,dirt=0,scratches=0,cache=None,
                        **dict.fromkeys(s.EFFECTS,0.))
                    with redirect_stdout(io.StringIO()):
                        s.render(args,capture=f.write)
                else:
                    render_path.render(hdr,model,output,projection_mode=tag,capture=f.write)
                elapsed=perf_counter()-start
            row=stats.setdefault(tag,dict(seconds=[]))
            row['seconds'].append(elapsed)
            row['median']=median(row['seconds'])
            if trial==0 and tag!='ref':
                row.update(compare(root,tag))
                row.update(signed_errors(root,tag))
            print(tag,elapsed,flush=True,file=sys.stderr)
            Path(output).unlink()
    return stats


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('hdr')
    with TemporaryDirectory() as tmp:
        print(json.dumps(measure(parser.parse_args().hdr,Path(tmp)),indent=2))
