"""Full-shot sampling error in code values relative to a dense pupil integral."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from pupil_render import RayScene, Prescription
from rack_focus import PAD, Rack, brass, develop, shot, project_background


def measure(source,frames=150,reference=65536,counts=(512,2048,4096,16384),
            threads=4,lens=Prescription(),legacy=True):
    cv.setNumThreads(1)
    image=cv.imread(str(source),-1)
    if image is None or image.shape!=(1024,2048,3) or image.dtype!=np.float32:
        raise ValueError('Expected Zwinger Night 2K HDR')
    rack=Rack(image[:,:,::-1],(222.,6.),.45)
    scene=RayScene(project_background(image[:,:,::-1],(222.,6.)),brass(),PAD)
    if frames<2 or reference in counts or len(set(counts))!=len(counts):
        raise ValueError('Need at least two frames and distinct sample counts')
    modes=[reference,*counts]
    if legacy:
        if lens!=Prescription():
            raise ValueError('The strip reference only supports ideal defocus')
        modes.append('strips112')
    history={}
    for i in range(frames):
        focus,center=shot(i/(frames-1))
        row={'index':i,'focus':float(focus)}
        for n in modes:
            start=perf_counter()
            if n=='strips112':
                raw=rack.linear(focus,center,threads=threads)
            else:
                raw=scene.linear(focus,center,lens,count=n,threads=threads)
            elapsed=perf_counter()-start
            display=develop(cv.GaussianBlur(raw,(0,0),.72),rack.exposure)
            if n==reference:
                target=display.astype(np.int16)
                row['reference_ms']=1000*elapsed
                continue
            error=display-target
            absolute=np.abs(error)
            delta=np.abs(error-history[n]) if i else None
            row[str(n)]=dict(ms=1000*elapsed,mae=absolute.mean(),maximum=int(absolute.max()),
                             over2=(absolute>2).mean(),
                             delta=None if i==0 else delta.mean())
            history[n]=error
        yield row


def summary(rows):
    if [row['index'] for row in rows]!=list(range(len(rows))) or len(rows)<2:
        raise ValueError('Missing or unordered frames')
    result=dict(frames=len(rows),reference_ms=np.mean([row['reference_ms'] for row in rows]))
    for name in rows[0]:
        if not isinstance(rows[0][name],dict):
            continue
        series=[row[name] for row in rows]
        peak=max(range(len(series)),key=lambda i:series[i]['maximum'])
        result[name]={k:np.mean([s[k] for s in series if s[k] is not None])
                      for k in ('ms','mae','over2','delta')}
        result[name].update(peak_frame=rows[peak].get('frame',peak),maximum=series[peak]['maximum'])
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('--frames',type=int,default=150)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--reference',type=int,default=65536)
    parser.add_argument('--counts',type=int,nargs='+',default=[512,2048,4096,16384])
    args=parser.parse_args()
    for row in measure(**vars(args)):
        print(json.dumps(row),flush=True)
