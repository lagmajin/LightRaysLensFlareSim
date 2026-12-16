"""Paired measurements of the bounded halo, with raw RGB and temporal errors."""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from unittest.mock import patch

from benchmark_sequence import compare
import numpy as np
import sunlight as s


def signed_errors(root,levels):
    def frames(tag):
        return np.memmap(root/f'check-{tag}.mp4.rgb','uint8','r',shape=(s.N,s.H,s.W,3))
    lo=hi=step=0
    prev=None
    for a,b in zip(frames('ref'),frames(levels)):
        diff=a.astype(np.int16)-b
        lo=min(lo,int(diff.min()))
        hi=max(hi,int(diff.max()))
        if prev is not None:
            step=max(step,int(np.max(np.abs(diff-prev))))
        prev=diff
    return dict(min_signed=lo,max_signed=hi,peak_step=step)


def measure(hdr,root,cache,joint=False):
    root.mkdir(parents=True,exist_ok=False)
    display=s.display
    results={}
    for levels in (0,8,16,32):
        tag=str(levels) if levels else 'ref'
        output=str(root/f'check-{tag}.mp4')
        settings=argparse.Namespace(hdr=hdr,output=output,fast=True,transport=True,
            key_step=6,scatter=.004,gain=10,shutter=90,samples=4,seed=881,
            halo_levels=0 if joint else levels,effect_levels=levels if joint else 0,compare_surface=False,dirt=0,scratches=0,cache=cache,
            **dict.fromkeys(s.EFFECTS,0.))
        log=io.StringIO()
        with open(output+'.rgb','xb') as raw:
            def capture(image):
                rgb=display(image)
                raw.write(rgb)
                return rgb
            with patch.object(s,'display',capture),redirect_stdout(log):
                s.render(settings)
        row=json.loads(log.getvalue())
        if levels:
            row.update(compare(root,tag))
            row.update(signed_errors(root,levels))
        results[levels]=row
    return results


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--joint',action='store_true')
    parser.add_argument('hdr')
    parser.add_argument('root',type=Path)
    parser.add_argument('cache')
    print(json.dumps(measure(**vars(parser.parse_args())),indent=2))
