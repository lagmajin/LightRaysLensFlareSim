"""Warm-cache response benchmark. The source is the original float response."""
import argparse
import json
import io
from contextlib import redirect_stdout
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from response import convert,replay
from benchmark_loss import compare,signed_errors


def measure(source,root):
    root.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    compact=root/'compact.npy'
    convert(source,compact)
    result=dict(convert_s=perf_counter()-start)
    files={'ref':source,'compact':compact}
    for tag,path in files.items():
        result[tag]=dict(bytes=path.stat().st_size,read_s=[],total_s=[],compute_s=[])
        with open(root/f'check-{tag}.mp4.rgb','xb') as raw,redirect_stdout(io.StringIO()):
            replay(path,str(root/f'check-{tag}.mp4'),25.,.02,capture=raw.write)
    result['error']=dict(**compare(root,'compact'),**signed_errors(root,'compact'))
    for i in range(3):
        for tag in (list(files) if i%2==0 else list(reversed(files))):
            path=files[tag]
            data=np.load(path,mmap_mode='r',allow_pickle=False)
            frame=np.empty_like(data[0],subok=False)
            start=perf_counter()
            for a in data:
                np.copyto(frame,a)
            result[tag]['read_s'].append(perf_counter()-start)
            del data,frame
            log=io.StringIO()
            with redirect_stdout(log):
                replay(path,str(root/f'{tag}-{i}.mp4'),25.,.02)
            row=json.loads(log.getvalue())
            result[tag]['total_s'].append(row['total_s'])
            result[tag]['compute_s'].append(row['develop_s'])
    for tag in files:
        r=result[tag]
        r['medians']={k:median(v) for k,v in r.items() if isinstance(v,list)}
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('root',type=Path)
    print(json.dumps(measure(**vars(p.parse_args())),indent=2))
