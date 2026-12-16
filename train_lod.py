"""Estimate fourth-difference power from two separate solar latitudes."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import cv2 as cv

from optical_path import direct,N
from sunlight import separate


def power(images):
    queue=deque(maxlen=5)
    values=[]
    for x in images:
        queue.append(x)
        if len(queue)==5:
            a,b,c,d,e=queue
            diff=(a+e)-4*(b+d)+6*c
            values.append(np.sum(diff*diff,dtype=float))
    return np.pad(values,2,mode='edge')


def calibrate(sequences):
    score=np.mean([power(seq) for seq in sequences],axis=0)
    return (score/score.mean()).tolist()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('hdr')
    args=parser.parse_args()
    lat=separate(cv.imread(args.hdr,-1)[:,:,::-1])[2]
    with ProcessPoolExecutor(4) as pool:
        sequences=(pool.map(direct,[(i,lat+np.deg2rad(off)) for i in range(N)]) for off in (-3,3))
        print(json.dumps(calibrate(sequences),indent=2))
