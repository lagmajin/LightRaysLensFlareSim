"""Read linear RGB ghost passes. Keep time interpolation independent of workers."""
from bisect import bisect_left
from functools import lru_cache
import json
from pathlib import Path

import cv2 as cv
import numpy as np


class GhostCache:
    def __init__(self, folder, expected, stride=None, sigma=5., method='linear'):
        if method not in ('linear','cubic'):
            raise ValueError('Unknown interpolation method')
        self.method = method
        self.folder = Path(folder)
        self.settings = json.loads((self.folder/'lens.json').read_text())
        for field,value in expected.items():
            if self.settings.get(field)!=value:
                raise ValueError(f'Incompatible {field} in ghost cache')
        self.shape = (self.settings['height'],self.settings['width'],3)
        self.sigma = sigma*self.shape[1]/960
        last = self.settings['frames']-1
        if stride is None:
            self.keys = [i for i in range(last+1) if self.path(i).is_file()]
        else:
            self.keys = sorted(set(range(0,last,stride))|{last})
        if not self.keys or self.keys[0]!=0 or self.keys[-1]!=last:
            raise ValueError('Both endpoint frames are required')
        for i in self.keys:
            if not self.path(i).is_file():
                raise ValueError(f'Missing cache frame {i}')
        self.load = lru_cache(maxsize=4)(self._load)

    def path(self,i):
        return self.folder/f'{i:04d}.npy'

    def _load(self,i):
        a = np.load(self.path(i),allow_pickle=False)
        if a.shape!=self.shape or a.dtype!=np.float32 or not np.isfinite(a).all():
            raise ValueError(f'Invalid ghost frame {i}')
        if self.sigma>0:
            # Reconstruction filter in output pixel units, zero beyond sensor.
            a = cv.GaussianBlur(a,(0,0),self.sigma,borderType=cv.BORDER_CONSTANT)
        return a

    def at(self,i):
        if not 0<=i<=self.keys[-1]:
            raise IndexError(i)
        j = bisect_left(self.keys,i)
        b = self.keys[j]
        if i==b:
            return self.load(b)
        a = self.keys[j-1]
        t = (i-a)/(b-a)
        left,right = self.load(a),self.load(b)
        if self.method=='linear':
            return cv.addWeighted(left,1-t,right,t,0)
        # Non-uniform Hermite tangents account for the shorter final interval.
        # Limit each RGB channel to the endpoints to avoid overshoot at edges.
        before = self.keys[max(0,j-2)]
        after = self.keys[min(len(self.keys)-1,j+1)]
        m0 = cv.subtract(right,self.load(before))
        m1 = cv.subtract(self.load(after),left)
        blend = t*t*(3-2*t)
        value = cv.addWeighted(left,1-blend,right,blend,0)
        cv.addWeighted(value,1,m0,t*(1-t)**2*(b-a)/(b-before),0,dst=value)
        cv.addWeighted(value,1,m1,-t*t*(1-t)*(b-a)/(after-a),0,dst=value)
        return np.clip(value,cv.min(left,right),cv.max(left,right),out=value)
