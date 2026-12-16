"""Measure RGB before H.264. Provide an empty directory with 1 GiB free."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import sunlight as s


def compare(root,name):
    def frames(tag):
        return np.memmap(root/f'check-{tag}.mp4.rgb','uint8','r',shape=(s.N,s.H,s.W,3))
    err=[]
    steps=[]
    peak=0
    changed=0
    previous=None
    for a,b in zip(frames('ref'),frames(name)):
        diff=a.astype('f')-b
        err.append(float(np.mean(diff**2,dtype=float)))
        peak=max(peak,int(abs(diff).max()))
        changed+=np.count_nonzero(diff)
        if previous is not None:
            steps.append(float(np.mean((diff-previous)**2,dtype=float)))
        previous=diff
    return dict(rmse=np.sqrt(np.mean(err)),peak=peak,worst_frame=int(np.argmax(err)),
                worst_rmse=np.sqrt(max(err)),step_rmse=np.sqrt(np.mean(steps)),
                fraction_changed=changed/(s.N*s.W*s.H*3))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('hdr')
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    args.root.mkdir(parents=True,exist_ok=True)
    display=s.display
    for tag,interval in [('ref',6),('opt',6),('sparse',12)]:
        output=str(args.root/f'check-{tag}.mp4')
        settings=argparse.Namespace(hdr=args.hdr,output=output,fast=True,transport=tag!='ref',
            key_step=interval,scatter=.004,gain=10,shutter=90,samples=4,seed=881,
            compare_surface=False,dirt=0,scratches=0,cache=args.root/'cache',
            **dict.fromkeys(s.EFFECTS,0.))
        with open(output+'.rgb','xb') as raw:
            def capture(image):
                rgb=display(image)
                raw.write(rgb)
                return rgb
            with patch.object(s,'display',capture):
                s.render(settings)
    print(json.dumps({tag:compare(args.root,tag) for tag in ('opt','sparse')},indent=2))
