"""Residual restoration for interleaved 100 nm triplet ghost keys only."""
from functools import lru_cache
import json
from pathlib import Path

import cv2 as cv
import numpy as np


def features(image):
    # Keep all operations homogeneous in intensity. No bias or tone curve.
    h,w=image.shape[:2]
    small=cv.resize(image,(w//4,h//4),interpolation=cv.INTER_AREA)
    bands=[cv.GaussianBlur(small,(0,0),sigma,borderType=cv.BORDER_CONSTANT)-small
           for sigma in (1.25,3.,6.)]
    return np.concatenate([small,*bands],axis=-1)


@lru_cache(maxsize=2)
def coefficients(strata):
    values=json.loads(Path(__file__).with_name('spectral_weights.json').read_text())
    arrays=tuple(np.array(values[str(strata)][name],dtype='f') for name in ('linear','first','second'))
    if [a.shape for a in arrays]!=[(12,3),(12,32),(32,3)] or not all(np.isfinite(a).all() for a in arrays):
        raise ValueError('Invalid ghost filter coefficients')
    for a in arrays:
        a.flags.writeable=False
    return arrays


def restore(image,strata,method):
    if method=='none':
        return image
    if strata not in (3,4) or method not in ('linear','neural'):
        raise ValueError('Use a trained split and a known filter')
    linear,first,second=coefficients(strata)
    small=features(image)
    flat=small.reshape(-1,12)
    if method=='linear':
        correction=cv.gemm(flat,linear,1,None,0)
    else:
        hidden=cv.gemm(flat,first,1,None,0)
        np.maximum(hidden,0,out=hidden)
        correction=cv.gemm(hidden,second,1,None,0)
    delta=cv.resize(correction.reshape(*small.shape[:2],3),image.shape[1::-1])
    np.add(image,delta,out=delta)
    return np.maximum(delta,0,out=delta)
