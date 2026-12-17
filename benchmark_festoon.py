"""Compare split and uniform pupil sampling on the cinematic shots."""
import argparse
import json
from pathlib import Path
from time import thread_time

import cv2 as cv
import numpy as np

from festoon import setup, Sampling, display, pose, Prescription


# name, lens, blades, f-stop, clipping, reverse focus
SHOTS=[
    ('vignaioli_night',Prescription(620,135,.24,5),0,1.2,.62,False),
    ('zwinger_night',Prescription(-850,90),6,1.4,.42,True),
    ('modern_buildings_night',Prescription(900,190,.06,6),9,1.2,.88,False),
]


def timeline(frames,sweep):
    if frames<2 or (sweep and frames!=150):
        raise ValueError('Pair sampling requires the original 150-frame timeline')
    if sweep:
        # Adjacent pairs from the two focus holds and the transition.
        return [j for start in (0,20,36,52,68,84,100,116,132,148)
                for j in (start,start+1)]
    return range(frames)


def measure(folder,index,frames=150,sweep=False,dense=False):
    if sweep and dense:
        raise ValueError('Choose one pair study')
    selected=timeline(frames,sweep or dense)
    cv.setNumThreads(1)
    name,lens,blades,stop,clip,reverse=SHOTS[index]
    scene=setup(folder/(name+'_2k.hdr'))
    models={'reference':Sampling(scene,65536 if dense else 16384)}
    if dense:
        models.update(uniform4096=Sampling(scene,4096),uniform16384=Sampling(scene,16384),
                      split1024=Sampling(scene,16384,1024),bright65536=Sampling(scene,65536,1024))
    elif sweep:
        for threshold in (.1,.4,1.6,6.4):
            models[f'T{threshold}']=Sampling(scene,16384,1024,threshold)
    else:
        models.update(uniform4096=Sampling(scene,4096),split512=Sampling(scene,16384,512),
                      split1024=Sampling(scene,16384,1024))
    history={}
    times=np.linspace(0,1,frames)
    for i,frame in enumerate(selected):
        t=times[frame]
        if i and frame!=selected[i-1]+1:
            history.clear()
        focus=pose(1-t if reverse else t)[0]
        center=pose(t)[1]
        record={'source':name,'index':i,'frame':frame}
        for mode,model in models.items():
            start=thread_time()
            out=model.linear(focus,center,lens,blades,stop,clip,threads=1)
            elapsed=1000*(thread_time()-start)
            image=display(out)
            if mode=='reference':
                record['reference_ms']=elapsed
                ref=image.astype(np.int16)
                continue
            err=image-ref
            absolute=np.abs(err)
            delta=np.abs(err-history[mode]) if mode in history else None
            history[mode]=err
            record[mode]=dict(ms=elapsed,mae=absolute.mean(),maximum=int(absolute.max()),
                              over2=(absolute>2).mean(),delta=None if delta is None else delta.mean())
        yield record


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--shot',type=int,choices=range(3),required=True)
    parser.add_argument('--frames',type=int,default=150)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--dense',action='store_true',help='Check ten frame pairs against 65536 rays')
    group.add_argument('--sweep',action='store_true',help='Compare four thresholds on ten frame pairs')
    args=parser.parse_args()
    for row in measure(args.folder,args.shot,args.frames,args.sweep,args.dense):
        print(json.dumps(row),flush=True)
