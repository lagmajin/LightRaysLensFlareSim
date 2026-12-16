"""Compare AVX2 and opt-in AVX-512 in fresh processes with balanced ordering."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

from bundle_trace import library


def measure(hdr):
    lib=library()
    if not (lib.bundle_avx2() and lib.bundle_avx512()):
        raise RuntimeError('Both AVX2 and AVX-512F are required')
    result={}
    for name,cmd,field,digest in (
        ('ghost',['benchmark_sparse.py',hdr],'seconds','linear_sha256'),
        ('movie',['benchmark_window.py',hdr,'--trial','stream','--neural'],'wall_s','rgb_sha256')):
        rows=[]
        for mode in (0,1,1,0,1,0,0,1):
            env=dict(os.environ,LUMA_EXPERIMENTAL_AVX512=str(mode),OPENBLAS_NUM_THREADS='1')
            args=[sys.executable,str(Path(__file__).with_name(cmd[0])),*cmd[1:]]
            data=json.loads(subprocess.check_output(args,env=env))
            seconds=data[field] if name=='movie' else median(data[field])
            rows.append(dict(isa='avx512' if mode else 'avx2',seconds=seconds,raw=data))
            print(name,rows[-1]['isa'],round(seconds,3),file=sys.stderr,flush=True)
        if len({r['raw'][digest] for r in rows})!=1:
            raise RuntimeError(f'{name} output mismatch')
        result[name]=dict(trials=rows,median_s={isa:median(r['seconds'] for r in rows if r['isa']==isa)
                                                for isa in ('avx2','avx512')})
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('hdr')
    print(json.dumps(measure(parser.parse_args().hdr),indent=2))
