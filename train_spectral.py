"""Reproduce the spectral residual model. Use OPENBLAS_NUM_THREADS=1."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from bundle_trace import key as native_key
from spectral_filter import features
from sunlight import key,separate

OFFSETS=(-3,3)


def sample_job(job):
    root,index,latitude=job
    params=(index%25*6,latitude,100.)
    np.save(root/f'{index}.npy',key(params))
    for strata in (3,4):
        np.save(root/f's{strata}-{index}.npy',native_key(params,strata))


def generate(hdr,folder):
    _,_,lat,_=separate(cv.imread(hdr,cv.IMREAD_UNCHANGED)[:,:,::-1])
    folder.mkdir(exist_ok=False,parents=True)
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(sample_job,[(folder,i,lat+np.deg2rad(OFFSETS[i//25])) for i in range(50)]))


def rows(folder,strata):
    x=[]
    y=[]
    rng=np.random.default_rng(943)
    for i in range(50):
        ref=np.load(folder/f'{i}.npy')*1e8
        est=np.load(folder/f's{strata}-{i}.npy')*1e8
        f=features(est)
        target=cv.resize(ref-est,f.shape[1::-1],interpolation=cv.INTER_AREA)
        idx=rng.choice(f.shape[0]*f.shape[1],size=4000,replace=False)
        x.append(f.reshape(-1,12)[idx])
        y.append(target.reshape(-1,3)[idx])
    return np.concatenate(x),np.concatenate(y)


def fit(x,y,iters=4000):
    rng=np.random.default_rng(71)
    linear=np.linalg.lstsq(x,y,rcond=None)[0]
    scales=np.maximum(x.std(axis=0),1e-5)
    z=x/scales
    a=rng.normal(0,np.sqrt(2/12),(12,32)).astype('f')
    b=np.zeros((32,3),'f')
    first=[np.zeros_like(m) for m in (a,b)]
    second=[np.zeros_like(m) for m in (a,b)]
    factor=max(float(y.std()),1e-10)
    for epoch in range(1,iters+1):
        idx=rng.integers(0,len(x),size=1024)
        batch=z[idx]
        h=np.maximum(0,batch@a)
        d=h@b-y[idx]/factor
        for j,(g,p) in enumerate(zip([batch.T@((d@b.T)*(h>0)),h.T@d],[a,b])):
            first[j]=.9*first[j]+.1*g
            second[j]=.999*second[j]+.001*g*g
            p-=.003*first[j]/(1-.9**epoch)/(np.sqrt(second[j]/(1-.999**epoch))+1e-8)
    return dict(linear=linear.tolist(),first=(a/scales[:,None]).tolist(),second=(b*factor).tolist())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--generate',metavar='HDR')
    args=p.parse_args()
    if args.generate:
        generate(args.generate,args.folder)
    models={k:fit(*rows(args.folder,k)) for k in (3,4)}
    args.output.write_text(json.dumps(models,indent=2)+'\n')
