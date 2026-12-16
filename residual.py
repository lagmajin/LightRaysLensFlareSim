"""Four-key ghost midpoint. Native code is optional and CPU-dispatched."""
import ctypes as ct
from functools import lru_cache
import json
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def weights():
    w=np.asarray(json.loads(Path(__file__).with_name('residual.json').read_text()),dtype='f')
    if w.shape!=(4,8) or not np.isfinite(w).all():
        raise ValueError('Invalid residual weights')
    w.flags.writeable=False
    return w


@lru_cache(maxsize=1)
def kernel():
    try:
        lib=ct.CDLL(str(Path(__file__).with_name('fused_hdr.so').resolve()))
        if not lib.has_avx2():
            return None
        fn=lib.midpoint8
    except (OSError,AttributeError):
        return None
    fn.argtypes=[ct.c_void_p]*6+[ct.c_int]
    fn.restype=None
    return fn


def midpoint(a,b,c,d,learned=False,vector=True):
    images=(a,b,c,d)
    if any(v.dtype!=np.float32 or v.shape!=a.shape for v in images):
        raise ValueError('Expected identically shaped float32 arrays')
    w=weights() if learned else None
    fn=kernel() if vector else None
    if fn and a.size%8==0 and a.size<2**31 and all(v.flags.c_contiguous for v in images):
        out=np.empty_like(a)
        fn(out.ctypes.data,*(v.ctypes.data for v in images),
           w.ctypes.data if learned else None,a.size)
        return out
    x,y,z=a-b,c-b,d-c
    base=(b+c)*.5-(x+z)*.0625
    if learned:
        delta=np.zeros_like(a)
        for p,q,r,s in w.T:
            delta+=np.maximum(x*p+y*q+z*r,0)*s
        base+=delta
    return np.maximum(0,base)
