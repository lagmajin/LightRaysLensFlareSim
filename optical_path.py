"""Compile the triplet's angular response along the canal camera path."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from canal import H,W,N,camera

# Store a half-resolution, scaled linear field, before exposure and tone mapping.
SCALE=2**24
SHAPE=(H//2,W//2,3)


def signature(latitude):
    digest=hashlib.sha256()
    for name in ('canal.py','lens.py','bundle_trace.py','ray_bundle.c',
                 'spectral_filter.py','spectral_weights.json','optical_path.py'):
        digest.update(Path(__file__).with_name(name).read_bytes())
    digest.update(np.asarray([camera(i,latitude)[2] for i in range(N)],'<f8').tobytes())
    return digest.hexdigest()


def knots():
    return np.unique(np.r_[np.arange(0,N,2),N-1])


def weights(nodes,t):
    """Four-point local Lagrange basis, including the uneven final interval."""
    if not nodes[0]<=t<=nodes[-1]:
        raise ValueError('Outside compiled path')
    start=np.clip(np.searchsorted(nodes,t)-2,0,len(nodes)-4)
    subset=nodes[start:start+4]
    return [(int(start+j),float(np.prod([(t-y)/(x-y) for y in subset if x!=y])))
            for j,x in enumerate(subset)]


def direct(job):
    from bundle_trace import key
    from spectral_filter import restore
    i,latitude=job
    return restore(key((i,latitude,100.),3),3,'neural')


def sample(job):
    field=direct(job)
    small=cv.resize(field,SHAPE[1::-1],interpolation=cv.INTER_AREA)
    return (small*SCALE).astype(np.float16)


BUDGETS=(48,60,76)


def compile_path(latitude,path,adaptive=False,budget=76):
    if budget not in BUDGETS or (not adaptive and budget!=76):
        raise ValueError('Reduced budgets require adaptive mode and 48 or 60 nodes')
    start=perf_counter()
    nodes=knots()
    if adaptive:
        from temporal_lod import adaptive_nodes
        nodes=adaptive_nodes(latitude,budget)
    with ProcessPoolExecutor(4) as pool:
        fields=np.stack(list(pool.map(sample,[(int(i),latitude) for i in nodes])))
    if not np.isfinite(fields).all():
        raise ValueError('Optical field overflow')
    with open(path,'xb') as f:
        np.savez(f,signature=signature(latitude),fields=fields,nodes=nodes)
    return dict(seconds=perf_counter()-start,bytes=Path(path).stat().st_size,knots=len(nodes))


class OpticalPath:
    def __init__(self,path,latitude):
        self.nodes=knots()
        with np.load(path,allow_pickle=False) as data:
            if data['signature'].item()!=signature(latitude):
                raise ValueError('Camera path or optical model changed. Recompile.')
            if 'nodes' in data:
                nodes=data['nodes']
                if (nodes.dtype.kind!='i' or nodes.ndim!=1 or nodes.size not in BUDGETS or nodes[0]!=0
                    or nodes[-1]!=N-1 or np.any(nodes<0) or np.any(nodes>=N)
                    or np.any(np.diff(nodes)<=0)):
                    raise ValueError('Invalid temporal nodes')
                self.nodes=nodes.astype(int)
            self.fields=data['fields']
        if (self.fields.shape!=(len(self.nodes),*SHAPE) or self.fields.dtype!=np.float16
            or not np.isfinite(self.fields).all() or self.fields.min()<0):
            raise ValueError('Invalid optical field')
        self.decode=lru_cache(maxsize=6)(lambda i:self.fields[i].astype('f')/SCALE)

    def evaluate(self,t):
        small=np.zeros(SHAPE,'f')
        for i,w in weights(self.nodes,t):
            if w:
                cv.addWeighted(small,1,self.decode(i),w,0,dst=small)
        field=cv.resize(small,(W,H),interpolation=cv.INTER_CUBIC)
        return np.maximum(field,0,out=field)


if __name__=='__main__':
    from sunlight import separate
    parser=argparse.ArgumentParser()
    parser.add_argument('hdr')
    parser.add_argument('output')
    parser.add_argument('--adaptive',action='store_true',help='Redistribute trace times')
    parser.add_argument('--budget',type=int,choices=BUDGETS,default=76)
    args=parser.parse_args()
    if not args.adaptive and args.budget!=76:
        parser.error('--budget 48 or 60 requires --adaptive')
    lat=separate(cv.imread(args.hdr,-1)[:,:,::-1])[2]
    print(json.dumps(compile_path(lat,args.output,args.adaptive,args.budget)))
