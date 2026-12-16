"""Compare x264 output settings on the same response and same CRF."""
import argparse
import io
import json
import statistics
from pathlib import Path
from contextlib import redirect_stdout

from response import replay


def measure(source,root):
    root.mkdir(parents=True,exist_ok=False)
    names=['medium','veryfast','ultrafast']
    rows={p:dict(seconds=[]) for p in names}
    for i in range(3):
        for preset in names[i:]+names[:i]:
            out=root/f'{preset}-{i}.mp4'
            log=io.StringIO()
            with redirect_stdout(log):
                replay(source,str(out),25.,.02,preset=preset)
            rows[preset]['seconds'].append(json.loads(log.getvalue())['total_s'])
            rows[preset]['bytes']=out.stat().st_size
    for row in rows.values():
        row['median_s']=statistics.median(row['seconds'])
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('root',type=Path)
    print(json.dumps(measure(**vars(p.parse_args())),indent=2))
