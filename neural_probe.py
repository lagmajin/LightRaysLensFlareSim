"""Compare a small learned ghost controller against interpolation on withheld keys."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2 as cv
import numpy as np

from sunlight import camera,separate,N


def network(x,p):
    a=np.maximum(0,x@p[0]+p[1])
    b=np.maximum(0,a@p[2]+p[3])
    return a,b,b@p[4]+p[5]


def initialize(widths):
    rng=np.random.default_rng(37)
    return [p for m,n in zip(widths,widths[1:]) for p in
            (rng.normal(0,np.sqrt(2/m),(m,n)).astype('f'),np.zeros(n,'f'))]


def train(x,y,steps=2500):
    p=initialize([x.shape[1],16,16,y.shape[1]])
    m=[np.zeros_like(v) for v in p]
    v=[np.zeros_like(a) for a in p]
    for i in range(1,steps+1):
        a,b,pred=network(x,p)
        d=(pred-y)/len(x)
        db=(d@p[4].T)*(b>0)
        da=(db@p[2].T)*(a>0)
        grad=[x.T@da,da.sum(0),a.T@db,db.sum(0),b.T@d,d.sum(0)]
        for j,g in enumerate(grad):
            m[j]=.9*m[j]+.1*g
            v[j]=.999*v[j]+.001*g*g
            p[j]-=.005*(m[j]/(1-.9**i))/(np.sqrt(v[j]/(1-.999**i))+1e-8)
    return p


def timed(fn,n):
    fn()
    values=[]
    for _ in range(5):
        t=perf_counter()
        for _ in range(n):
            fn()
        values.append((perf_counter()-t)*1000/n)
    return median(values)


def measure(folder,hdr):
    cv.setNumThreads(1)
    _,_,latitude,_=separate(cv.imread(hdr,cv.IMREAD_UNCHANGED)[:,:,::-1])
    keys=np.array([*range(0,N-1,6),N-1])
    fit=np.r_[np.arange(0,len(keys)-1,2),len(keys)-1]
    test=np.arange(1,len(keys)-1,2)
    x=np.array([camera(i,latitude)[2] for i in keys],dtype='f')
    x=(x-x[fit].mean(0))/x[fit].std(0)
    # Scale to convenient units. No held-out image enters the PCA or optimizer.
    images=np.stack([cv.resize(np.load(folder/f'{i}-100.0.npy'),(120,68),
                               interpolation=cv.INTER_AREA).ravel() for i in keys])*1e7
    start=perf_counter()
    mean=images[fit].mean(0)
    centered=images[fit]-mean
    basis=np.linalg.svd(centered,full_matrices=False)[2][:8].copy()
    target=centered@basis.T
    scale=target.std(0)
    weights=train(x[fit],target/scale)
    training=perf_counter()-start

    def predict(features):
        return np.maximum(0,mean+(network(features,weights)[2]*scale)@basis)

    def interpolate():
        return cv.addWeighted(images[0],.5,images[2],.5,0)

    ref=images[test]
    def error(a):
        return float(np.linalg.norm(a-ref)/np.linalg.norm(ref))
    predicted=predict(x[test])
    linear=(images[test-1]+images[test+1])*.5
    dense=initialize([11,16,16,3])
    pixels=np.random.default_rng(14).random((960*540,11),dtype='f')
    return dict(train_keys=keys[fit].tolist(),test_keys=keys[test].tolist(),
        params=sum(a.size for a in weights),basis_bytes=basis.nbytes+mean.nbytes+scale.nbytes,
        train_s=training,linear_rel=error(linear),mlp_rel=error(predicted),
        projection_rel=error(mean+((ref-mean)@basis.T)@basis),
        controller_ms=timed(lambda:network(x[:1],weights),500),
        with_basis_ms=timed(lambda:predict(x[:1]),100),
        linear_ms=timed(interpolate,500),
        dense_ms=timed(lambda:network(pixels,dense),1))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('hdr')
    print(json.dumps(measure(**vars(p.parse_args())),indent=2))
