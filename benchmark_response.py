"""Measure precomputed responses against a fresh full-grid fused render."""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path

from benchmark_loss import signed_errors
from benchmark_sequence import compare
from response import bake,replay
import sunlight as s


def measure(hdr,root,cache):
    root.mkdir(parents=True,exist_ok=False)
    path=root/'response.npy'
    result={}

    def record(tag,run):
        output=str(root/f'check-{tag}.mp4')
        log=io.StringIO()
        with redirect_stdout(log),open(output+'.rgb','xb') as raw:
            run(output,raw.write)
        return json.loads(log.getvalue())

    result['bake']=record('bake',lambda out,save:bake(hdr,path,out,cache,capture=save))
    result['bytes']=path.stat().st_size
    gain,scatter=25.,.02
    settings=argparse.Namespace(hdr=hdr,fast=True,transport=True,key_step=6,
        scatter=scatter,gain=gain,shutter=90,samples=4,seed=881,fusion='full',
        compare_surface=False,dirt=0,scratches=0,cache=cache,**dict.fromkeys(s.EFFECTS,0.))

    def direct(output,save):
        settings.output=output
        s.render(settings,capture=save)

    result['direct']=record('ref',direct)
    result['replay']=record('adjusted',lambda out,save:replay(path,out,gain,scatter,capture=save))
    result.update(compare(root,'adjusted'))
    result.update(signed_errors(root,'adjusted'))
    result['timings']=[]
    for i in range(3):
        log=io.StringIO()
        with redirect_stdout(log):
            replay(path,str(root/f'repeat-{i}.mp4'),gain,scatter)
        result['timings'].append(json.loads(log.getvalue()))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('hdr')
    p.add_argument('root',type=Path)
    p.add_argument('cache')
    print(json.dumps(measure(**vars(p.parse_args())),indent=2))
