"""Alternate replay order with the encoder enabled."""
import argparse
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from statistics import median

from response import replay


def measure(source,folder):
    folder.mkdir(exist_ok=False,parents=True)
    times={'scalar':[],'auto':[]}
    for i in range(6):
        for mode in (list(times) if i%2 else list(reversed(times))):
            log=io.StringIO()
            with redirect_stdout(log):
                replay(source,str(folder/f'{mode}-{i}.mp4'),25.,.02,
                       preset='ultrafast',simd=mode)
            row=json.loads(log.getvalue())
            if row['avx2']!=(mode=='auto'):
                raise RuntimeError('Expected AVX2 for float32 auto mode')
            if i:
                times[mode].append(row['total_s'])
    return {k:dict(seconds=v,median_s=median(v)) for k,v in times.items()}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source')
    p.add_argument('folder',type=Path)
    print(json.dumps(measure(**vars(p.parse_args())),indent=2))
