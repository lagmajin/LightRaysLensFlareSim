"""Measure decoded H.264 against uncompressed float-response RGB output."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from sunlight import H,N,W


def measure(rgb,folder):
    ref=np.memmap(rgb,'uint8','r',shape=(N,H,W,3))
    rows={}
    for name in ['medium','veryfast','ultrafast']:
        stream=cv.VideoCapture(str(folder/f'{name}-0.mp4'))
        errors=[]
        steps=[]
        prev=None
        for target in ref:
            ok,bgr=stream.read()
            if not ok:
                raise ValueError('Missing frame')
            diff=cv.cvtColor(bgr,cv.COLOR_BGR2RGB).astype('f')-target
            errors.append(np.mean(diff**2,dtype=float))
            if prev is not None:
                steps.append(np.mean((diff-prev)**2,dtype=float))
            prev=diff
        stream.release()
        rows[name]=dict(rmse=np.sqrt(np.mean(errors)),step_rmse=np.sqrt(np.mean(steps)))
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('rgb',type=Path)
    p.add_argument('folder',type=Path)
    print(json.dumps(measure(**vars(p.parse_args())),indent=2))
