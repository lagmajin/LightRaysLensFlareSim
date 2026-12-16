"""Check the two principal street lamps using the original pan geometry."""
import argparse
import json

import cv2 as cv
import numpy as np

from night_video import Tracker
from promenade import N,H,W,LAMPS,camera


def measure(video):
    cap=cv.VideoCapture(video)
    tracker=Tracker()
    rows=[[],[]]
    try:
        for i in range(N):
            ok,image=cap.read()
            if not ok or image.shape[:2]!=(H,W):
                raise ValueError('Expected the original 720p PromenadePlate video')
            tracks=tracker.update(image)
            src=np.float64([[p[:2] for p in LAMPS[:2]]])
            centres=cv.perspectiveTransform(src,camera(1672,941,i/(N-1)))[0]
            for row,centre in zip(rows,centres):
                if tracks:
                    nearest=min(tracks,key=lambda t:np.linalg.norm(t.pos-centre))
                    err=float(np.linalg.norm(nearest.pos-centre))
                    if err<6:
                        row.append((i,err,nearest.power,nearest.age))
    finally:
        cap.release()
    results=[]
    for row in rows:
        stats=dict(detected=len(row),frames=N)
        if row:
            idx,errors,power,age=np.asarray(row).T
            stats.update(mean_px=float(errors.mean()),max_px=float(errors.max()),
                         restarts=int(np.sum(age[1:]==1)))
            steps=np.abs(np.diff(power))[np.diff(idx)==1]
            if steps.size:
                stats['peak_step_over_mean']=float(steps.max()/power.mean())
        results.append(stats)
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('video')
    print(json.dumps(measure(p.parse_args().video),indent=2))
