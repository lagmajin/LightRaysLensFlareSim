"""Cold HDR sequence benchmark, ordered trials and pre-encode verification."""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from benchmark_sequence import compare
from benchmark_loss import signed_errors
import sunlight as s

# tag, ray backend, sampling interval, interpolation, restoration
CASES=[
    ('ref','numpy',1,'full','none'),
    ('legacy','numpy',6,'full','none'),
    ('residual','numpy',6,'residual','none'),
    ('bundle','bundle',1,'full','none'),
    ('split3','split3',1,'full','none'),
    ('split4','split4',1,'full','none'),
    ('split3-linear','split3',1,'full','linear'),
    ('split4-linear','split4',1,'full','linear'),
    ('split3-neural','split3',1,'full','neural'),
    ('split4-neural','split4',1,'full','neural'),
]


def measure(hdr,root,repeats=3,reel=False):
    if repeats<1:
        raise ValueError('At least one trial is required')
    root.mkdir(parents=True,exist_ok=False)
    results={}
    with TemporaryDirectory(dir=root) as scratch:
        raw=Path(scratch)
        for trial in range(repeats):
            order=CASES if trial%2==0 else CASES[::-1]
            shift=(trial//2)*3%len(order)
            for tag,tracer,step,mode,correction in order[shift:]+order[:shift]:
                path=(root if not trial else raw)/f'{tag}-{trial}.mp4'
                args=argparse.Namespace(hdr=hdr,output=str(path),fast=True,transport=True,
                    key_step=step,scatter=.004,gain=10,shutter=90,samples=4,seed=881,
                    tracer=tracer,ghost_mode=mode,spectral_filter=correction,
                    compare_surface=False,dirt=0,scratches=0,cache=None,
                    **dict.fromkeys(s.EFFECTS,0.))
                log=io.StringIO()
                pixels=raw/f'check-{tag}.mp4.rgb'
                with open(pixels,'xb') as f,redirect_stdout(log):
                    s.render(args,capture=f.write)
                stats=json.loads(log.getvalue())
                row=results.setdefault(tag,dict(traced_keys=stats['traced_keys'],trials=[]))
                total=stats['setup_s']+stats['render_s']
                row['trials'].append(dict(setup_s=stats['setup_s'],render_s=stats['render_s'],total_s=total))
                row['median_s']=median(t['total_s'] for t in row['trials'])
                if not trial and tag!='ref':
                    row.update(compare(raw,tag))
                    row.update(signed_errors(raw,tag))
                if trial or (tag!='ref' and not (reel and tag in ('legacy','split3','split3-neural'))):
                    pixels.unlink()
                if trial:
                    path.unlink()
                (root/'results.json').write_text(json.dumps(results,indent=2)+'\n')
                print(trial,tag,round(total,3),row.get('rmse'),row.get('peak'),flush=True)
            if not trial:
                if reel:
                    from bundle_reel import reel as encode
                    encode(raw,root/'errors.mp4')
                for file in raw.glob('check-*.mp4.rgb'):
                    file.unlink()
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('hdr')
    p.add_argument('root',type=Path)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--reel',action='store_true',help='Save a side-by-side error visualization')
    measure(**vars(p.parse_args()))
