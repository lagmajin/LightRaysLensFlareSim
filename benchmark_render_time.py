"""Alternate warm-cache render timings in a fresh output directory."""
import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import sys


def measure(hdr,cache,root):
    root.mkdir(parents=True,exist_ok=False)
    trials=[]
    for i,transport in enumerate([False,True,True,False,False,True]):
        cmd=[sys.executable,str(Path(__file__).with_name('sunlight.py')),hdr,
             str(root/f'{i}.mp4'),'--fast','--gain','10','--shutter','90',
             '--scatter','.004','--cache',cache]
        if transport:
            cmd.append('--transport')
        data=json.loads(subprocess.check_output(cmd))
        trials.append(dict(transport=transport,render_s=data['render_s'],setup_s=data['setup_s']))
    baseline,opt=[median(t['render_s'] for t in trials if t['transport']==flag)
                  for flag in (False,True)]
    return dict(trials=trials,baseline_s=baseline,transport_s=opt,speedup=baseline/opt)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('hdr')
    parser.add_argument('cache',help='Previously populated by sunlight.py')
    parser.add_argument('root',type=Path,help='New folder for six renders')
    print(json.dumps(measure(**vars(parser.parse_args())),indent=2))
