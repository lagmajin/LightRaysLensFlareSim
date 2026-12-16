"""Compare linear fields against direct tracing on identical sets of 150 frames."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

from optical_path import OpticalPath,direct,knots,signature,N,SCALE,SHAPE
from sunlight import separate
from temporal_lod import adaptive_nodes


def frames(folder,offset):
    for i in range(N):
        yield np.load(folder/f'{offset}_{i}.npy')


def measure(folder,lat,offset,nodes):
    model=folder/'evaluation.npz'
    fields=[]
    for i in nodes:
        x=np.load(folder/f'{offset}_{i}.npy')
        small=cv.resize(x,SHAPE[1::-1],interpolation=cv.INTER_AREA)
        fields.append((small*SCALE).astype(np.float16))
    np.savez(model,nodes=nodes,fields=fields,signature=signature(lat))
    path=OpticalPath(model,lat)
    model.unlink()
    power=error=delta=0.
    worst=[]
    for i,x in enumerate(frames(folder,offset)):
        d=path.evaluate(i)-x
        p=np.sum(x*x,dtype=float)
        e=np.sum(d*d,dtype=float)
        power+=p
        error+=e
        worst.append(float(np.sqrt(e/p)))
        if i:
            delta+=np.sum((d-last)**2,dtype=float)
        last=d
    return dict(relative_l2=float(np.sqrt(error/power)),step_over_signal=float(np.sqrt(delta/power)),
                worst=max(worst),worst_frame=int(np.argmax(worst)))


def validate(hdr,folder,generate=True,guard=True):
    latitude=separate(cv.imread(hdr,-1)[:,:,::-1])[2]
    results={}
    for offset in (-7,0,7):
        lat=latitude+np.deg2rad(offset)
        if generate:
            with ProcessPoolExecutor(4) as pool:
                for i,x in enumerate(pool.map(direct,[(i,lat) for i in range(N)])):
                    np.save(folder/f'{offset}_{i}.npy',x)
        fixed=knots()
        results[offset]={name:measure(folder,lat,offset,nodes) for name,nodes in
                         [('fixed',fixed),('adaptive',adaptive_nodes(lat,len(fixed),guard))]}
    return results


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('hdr')
    parser.add_argument('--unguarded',action='store_true')
    args=parser.parse_args()
    with TemporaryDirectory() as tmp:
        print(json.dumps(validate(args.hdr,Path(tmp),guard=not args.unguarded),indent=2))
