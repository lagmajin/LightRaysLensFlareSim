"""Compare time sampling of the visible solar diffraction pass only."""
import json
import sys
from time import perf_counter

import cv2 as cv
import numpy as np

from sunlight import camera, diffraction, disc, finite_psf, illuminate, separate


def measure(path):
    hdr=cv.imread(path,cv.IMREAD_UNCHANGED)[:,:,::-1]
    _,_,latitude,directions=separate(hdr)
    kernel=diffraction(rotation=12)
    frames=range(10,141,10)

    def exposure(i,n):
        center=np.rint(camera(i,latitude)[2])
        image=np.zeros((281,281,3),'f')
        for k in range(n):
            t=i+((k+.5)/n-.5)*.5
            yaw,pitch,source,_=camera(t,latitude)
            origin,core=finite_psf(kernel,disc(directions,yaw,pitch),source)
            illuminate(image,origin-center+140,core,1/n)
        return image

    reference=[exposure(i,32) for i in frames]
    denom=sum(np.sum(x*x,dtype=float) for x in reference)
    results=[]
    for n in (1,2,4,8):
        start=perf_counter()
        images=[exposure(i,n) for i in frames]
        seconds=perf_counter()-start
        error=sum(np.sum((a-b)**2,dtype=float) for a,b in zip(reference,images))
        results.append(dict(samples=n,relative_rms=float(np.sqrt(error/denom)),
                            ms_per_frame=seconds*1000/len(images)))
    return dict(frames=list(frames),shutter=180,reference_samples=32,results=results)


if __name__=='__main__':
    print(json.dumps(measure(sys.argv[1]),indent=2))
