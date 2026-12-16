"""Compare two decoded videos including the temporal difference of their errors."""
import argparse
import json

import cv2 as cv
import numpy as np


def measure(reference,candidate):
    a,b=map(cv.VideoCapture,(reference,candidate))
    errors=[]
    steps=[]
    prev=None
    try:
        while True:
            ok,x=a.read()
            other,y=b.read()
            if ok!=other:
                raise ValueError('Unequal durations')
            if not ok:
                break
            if x.shape!=y.shape:
                raise ValueError('Unequal dimensions')
            err=x.astype('f')-y
            errors.append(np.mean(err**2,dtype=float))
            if prev is not None:
                steps.append(np.mean((err-prev)**2,dtype=float))
            prev=err
    finally:
        a.release()
        b.release()
    if not steps:
        raise ValueError('Expected two readable video sequences')
    return dict(frames=len(errors),rmse=np.sqrt(np.mean(errors)),
                worst_frame_rmse=np.sqrt(max(errors)),step_rmse=np.sqrt(np.mean(steps)))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('reference')
    p.add_argument('candidate')
    print(json.dumps(measure(**vars(p.parse_args()))))
