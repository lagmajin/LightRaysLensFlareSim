"""Compare raw images, then time three runs per configuration without raw I/O."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from benchmark_sequence import compare
from benchmark_loss import signed_errors
import sunlight as s


def measure(hdr,root,cache):
    root.mkdir(parents=True,exist_ok=False)
    results={}
    modes=['off','full','pair']
    for mode in modes:
        tag='ref' if mode=='off' else mode
        output=str(root/f'check-{tag}.mp4')
        args=argparse.Namespace(hdr=hdr,output=output,fast=True,transport=True,
            key_step=6,scatter=.004,gain=10,shutter=90,samples=4,seed=881,
            fusion=mode,compare_surface=False,dirt=0,scratches=0,cache=cache,
            **dict.fromkeys(s.EFFECTS,0.))
        with open(output+'.rgb','xb') as raw:
            s.render(args,capture=raw.write)
        row={'render_s':[]}
        if mode!='off':
            row.update(compare(root,tag))
            row.update(signed_errors(root,tag))
        results[mode]=row
        (root/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    for i in range(3):
        for mode in modes[i:]+modes[:i]:
            cmd=[sys.executable,str(Path(s.__file__)),hdr,str(root/f'{mode}-{i}.mp4'),
                 '--fast','--transport','--gain','10','--shutter','90','--scatter','.004',
                 '--cache',cache,'--fusion',mode]
            results[mode]['render_s'].append(json.loads(subprocess.check_output(cmd))['render_s'])
            (root/'results.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('hdr')
    parser.add_argument('root',type=Path)
    parser.add_argument('cache')
    measure(**vars(parser.parse_args()))
