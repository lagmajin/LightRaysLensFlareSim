"""Paired CPU replay tests, excluding video encoding."""
import argparse
import json
from statistics import median
from time import perf_counter
import numpy as np
from fused import Fused


def measure(path,threads):
    data=np.load(path,mmap_mode='r',allow_pickle=False)
    scalar,vector=[Fused(np.zeros((1,1,3),'f'),threads,simd=b) for b in (False,True)]
    if not vector.simd:
        raise RuntimeError('AVX2 unavailable')
    def decoder(e):
        if data.dtype==np.uint32:
            return e.packed_decoder(25.,.02)
        return lambda x:e.develop(x,25.,.02)
    methods=[decoder(e) for e in (scalar,vector)]
    changed=sum(np.count_nonzero(methods[0](x)!=methods[1](x)) for x in data)
    times=[[],[]]
    for i in range(5):
        for j in (i%2,1-i%2):
            start=perf_counter()
            for x in data:
                methods[j](x)
            times[j].append(perf_counter()-start)
    a,b=map(median,times)
    return dict(threads=threads,changed=int(changed),seconds=times,scalar_s=a,avx2_s=b,speedup=a/b)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('original')
    p.add_argument('compact')
    a=p.parse_args()
    print(json.dumps({name:[measure(path,t) for t in (1,3)] for name,path in vars(a).items()},indent=2))
