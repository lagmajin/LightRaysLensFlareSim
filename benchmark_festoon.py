"""Compare split and uniform pupil sampling with the 16384-ray cinematic shots."""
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


def measure(folder,index,frames=150):
    if frames<2:
        raise ValueError('Expected at least two frames')
    cv.setNumThreads(1)
    name,lens,blades,stop,clip,reverse=SHOTS[index]
    scene=setup(folder/(name+'_2k.hdr'))
    models={'reference':Sampling(scene,16384),'uniform4096':Sampling(scene,4096),
            'split512':Sampling(scene,16384,512),'split1024':Sampling(scene,16384,1024)}
    history={}
    for i,t in enumerate(np.linspace(0,1,frames)):
        focus=pose(1-t if reverse else t)[0]
        center=pose(t)[1]
        record={'source':name,'index':i}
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
            delta=np.abs(err-history[mode]) if i else None
            history[mode]=err
            record[mode]=dict(ms=elapsed,mae=absolute.mean(),maximum=int(absolute.max()),
                              over2=(absolute>2).mean(),delta=None if i==0 else delta.mean())
        yield record


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--shot',type=int,choices=range(3),required=True)
    parser.add_argument('--frames',type=int,default=150)
    args=parser.parse_args()
    for row in measure(args.folder,args.shot,args.frames):
        print(json.dumps(row),flush=True)
