"""Matched projection, frame count and optical budget for temporal LOD."""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2 as cv
import numpy as np

from benchmark_loss import signed_errors
from benchmark_sequence import compare
from optical_path import OpticalPath,compile_path
import render_path
import sunlight as s


def measure(hdr,root,preview=None):
    latitude=s.separate(cv.imread(hdr,-1)[:,:,::-1])[2]
    stats={}
    for trial,order in enumerate([['fixed','adaptive'],['adaptive','fixed'],['fixed','adaptive']]):
        for tag in (['ref'] if not trial else [])+order:
            output=str(root/'out.mp4')
            row=stats.setdefault(tag,dict(compile_s=[],render_s=[]))
            if tag!='ref':
                model=root/'path.npz'
                info=compile_path(latitude,model,adaptive=tag=='adaptive')
                row['compile_s'].append(info['seconds'])
                row['nodes']=OpticalPath(model,latitude).nodes.tolist()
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
                    render_path.render(hdr,model,output,projection_mode='reference',capture=f.write)
                elapsed=perf_counter()-start
            row['render_s'].append(elapsed)
            if tag!='ref':
                row['median_render']=median(row['render_s'])
                row['median_compile']=median(row['compile_s'])
                if not trial:
                    row.update(compare(root,tag))
                    row.update(signed_errors(root,tag))
                    if tag=='adaptive':
                        if preview:
                            import shutil
                            with open(output,'rb') as source,open(preview,'xb') as dest:
                                shutil.copyfileobj(source,dest)
                model.unlink()
            Path(output).unlink()
            print(tag,elapsed,flush=True)
    return stats


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('hdr')
    parser.add_argument('results',type=Path)
    parser.add_argument('--preview',type=Path)
    args=parser.parse_args()
    with TemporaryDirectory() as tmp:
        args.results.write_text(json.dumps(measure(args.hdr,Path(tmp),args.preview),indent=2)+'\n')
