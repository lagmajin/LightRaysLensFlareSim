"""Sequence comparison with an independent cold cache per mode."""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from unittest.mock import patch

from benchmark_loss import signed_errors
from benchmark_sequence import compare
import sunlight as s


def measure(hdr,root,interpolation=False):
    root.mkdir(parents=True,exist_ok=False)
    display=s.display
    results={}
    modes=('full','linear','cubic','residual') if interpolation else ('full','linear','motion','haar','dct')
    for mode in modes:
        tag=mode if mode!='full' else 'ref'
        output=str(root/f'check-{tag}.mp4')
        settings=argparse.Namespace(hdr=hdr,output=output,fast=True,transport=True,
            key_step=6,scatter=.004,gain=10,shutter=90,samples=4,seed=881,
            ghost_mode=mode,compare_surface=False,dirt=0,scratches=0,cache=None,
            **dict.fromkeys(s.EFFECTS,0.))
        log=io.StringIO()
        with open(output+'.rgb','xb') as raw:
            def capture(image):
                rgb=display(image)
                raw.write(rgb)
                return rgb
            with patch.object(s,'display',capture),redirect_stdout(log):
                s.render(settings)
        row=json.loads(log.getvalue())
        if tag!='ref':
            row.update(compare(root,tag))
            row.update(signed_errors(root,tag))
        results[mode]=row
        (root/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    return results


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--interpolation',action='store_true')
    parser.add_argument('hdr')
    parser.add_argument('root',type=Path)
    print(json.dumps(measure(**vars(parser.parse_args())),indent=2))
