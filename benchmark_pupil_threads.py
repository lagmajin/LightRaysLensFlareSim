"""Wall time and thread invariance of linear RGB at three focus positions."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
from benchmark_festoon import SHOTS, Sampling, pose, setup


def measure(folder):
    cv.setNumThreads(1)
    for name,lens,blades,stop,clip,reverse in SHOTS:
        scene=setup(folder/(name+'_2k.hdr'))
        models={'uniform16384':Sampling(scene,16384),'uniform4096':Sampling(scene,4096),
                'split1024':Sampling(scene,16384,1024),'bright65536':Sampling(scene,65536,1024)}
        for i in (0,74,149):
            t=i/149
            focus=pose(1-t if reverse else t)[0]
            center=pose(t)[1]
            for mode,model in models.items():
                samples={n:[] for n in (1,2,3,4)}
                hashes=set()
                for n in (1,2,3,4,4,3,2,1):
                    start=perf_counter()
                    out=model.linear(focus,center,lens,blades,stop,clip,threads=n)
                    samples[n].append(1000*(perf_counter()-start))
                    hashes.add(hashlib.sha256(out).hexdigest())
                    if len(hashes)!=1:
                        raise RuntimeError(f'Thread mismatch in {name} {mode} frame {i}')
                yield dict(source=name,mode=mode,frame=i,sha256=hashes.pop(),ms=samples)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    for row in measure(parser.parse_args().folder):
        print(json.dumps(row),flush=True)
