"""Compare the current kernels to the published pre-optimization revision."""
import json
from statistics import median
import subprocess
from time import perf_counter
from types import ModuleType

import cv2 as cv
import numpy as np

import daylight
import lens


def original(name):
    mod=ModuleType(name)
    code=subprocess.check_output(['git','show',f'a87b092:{name}.py'])
    exec(compile(code,name+'.py','exec'),mod.__dict__)
    return mod


def compare(before,after,run):
    methods=[before,after]
    times=[[],[]]
    values=[None,None]
    for i in range(4):
        for j in (i%2,1-i%2):
            start=perf_counter()
            values[j]=run(methods[j])
            if i:
                times[j].append(perf_counter()-start)
    a,b=map(median,times)
    diff=np.asarray(values[0],float)-values[1]
    return dict(seconds=times,speedup=a/b,max_abs=float(abs(diff).max()),
                relative_l2=float(np.linalg.norm(diff)/np.linalg.norm(values[0])))


if __name__=='__main__':
    cv.setNumThreads(1)
    mask=np.random.default_rng(42).uniform(.3,1,(320,320)).astype('f')
    print(json.dumps(dict(
        psf=compare(original('daylight'),daylight,
                    lambda m:m.diffraction(rotation=12,transmission=mask)),
        ghosts=compare(original('lens'),lens,lambda m:np.stack([
            m.ghost_layer((540,960),pos,count=98304,bands=9,fstop=11,blades=7,
                          rotation=12,film_nm=100) for pos in [(480,270),(810,120)]]))
    ),indent=2))
