"""Learn a shared temporal residual from two independent solar latitudes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from canal import key
from sunlight import separate


def generate(hdr,folder):
    _,_,lat,_=separate(cv.imread(hdr,cv.IMREAD_UNCHANGED)[:,:,::-1])
    jobs=[(i,lat+np.deg2rad(offset),100.) for offset in [-3,3] for i in range(0,145,6)]
    folder.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(4) as pool:
        for j,result in enumerate(pool.map(key,jobs)):
            np.save(folder/f'{j}.npy',result)


def examples(folder):
    rng=np.random.default_rng(710)
    rows=[]
    for start in [0,25]:
        data=[np.load(folder/f'{i}.npy',mmap_mode='r') for i in range(start,start+25)]
        for i in range(3,23,2):
            indices=rng.integers(data[0].size,size=8192)
            a,b,y,c,d=[data[i+j].reshape(-1)[indices]*1e8 for j in [-3,-1,0,1,3]]
            cubic=(b+c)*.5-((a-b)+(d-c))*.0625
            rows.extend([np.stack([a-b,c-b,d-c,y-cubic],1),
                         np.stack([d-c,b-c,a-b,y-cubic],1)])
    return np.concatenate(rows)


def fit(rows,steps=3000):
    rng=np.random.default_rng(42)
    params=[rng.normal(0,.5,(3,8)).astype('f'),np.zeros((8,1),'f')]
    m=[np.zeros_like(x) for x in params]
    v=[np.zeros_like(x) for x in params]
    for i in range(1,steps+1):
        batch=rows[rng.integers(len(rows),size=1024)]
        x,y=batch[:,:3],batch[:,3:]
        hidden=np.maximum(x@params[0],0)
        diff=hidden@params[1]-y
        grads=[x.T@((diff@params[1].T)*(hidden>0)),hidden.T@diff]
        for j,g in enumerate(grads):
            m[j]=.9*m[j]+.1*g
            v[j]=.999*v[j]+.001*g*g
            params[j]-=.003*(m[j]/(1-.9**i))/(np.sqrt(v[j]/(1-.999**i))+1e-8)
    return np.concatenate([params[0],params[1].T])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--generate',metavar='HDR')
    args=p.parse_args()
    if args.generate:
        generate(args.generate,args.folder)
    weights=fit(examples(args.folder))
    args.output.write_text(json.dumps(weights.tolist(),indent=2)+'\n')
