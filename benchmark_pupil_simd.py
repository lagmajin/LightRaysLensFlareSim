"""Compare equal-quality AVX2 and opt-in AVX-512 on the night shots."""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
from time import thread_time
from unittest.mock import patch

import cv2 as cv
from benchmark_festoon import SHOTS, Sampling, pose, setup


def measure(folder):
    lib=ct.CDLL(str(Path(__file__).with_name('pupil_native.so')))
    if not (lib.pupil_avx2() and lib.pupil_avx512()):
        raise RuntimeError('This comparison requires both AVX2 and AVX-512F')
    cv.setNumThreads(1)
    for name,lens,blades,stop,clip,reverse in SHOTS:
        scene=setup(folder/(name+'_2k.hdr'))
        for mode,model in [('uniform4096',Sampling(scene,4096)),
                           ('split1024',Sampling(scene,16384,1024))]:
            for i in (0,16,32,50,74,98,117,132,149):
                t=i/149
                focus=pose(1-t if reverse else t)[0]
                center=pose(t)[1]
                samples={'avx2':[],'avx512':[]}
                hashes=set()
                for flag in '01101001':
                    with patch.dict('os.environ',LUMA_EXPERIMENTAL_AVX512=flag):
                        start=thread_time()
                        out=model.linear(focus,center,lens,blades,stop,clip,threads=1)
                        elapsed=1000*(thread_time()-start)
                    samples['avx512' if flag=='1' else 'avx2'].append(elapsed)
                    hashes.add(hashlib.sha256(out).hexdigest())
                    if len(hashes)!=1:
                        raise RuntimeError(f'Float RGB mismatch in {name} {mode} frame {i}')
                yield dict(source=name,mode=mode,frame=i,sha256=hashes.pop(),ms=samples)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    for row in measure(parser.parse_args().folder):
        print(json.dumps(row),flush=True)
