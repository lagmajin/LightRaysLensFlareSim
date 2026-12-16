"""Compare parent peak RSS and exact RGB digests in isolated Linux processes."""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


def trial(hdr,stream,neural=False,pair=False):
    import sunlight as s
    with TemporaryDirectory() as tmp:
        args=argparse.Namespace(hdr=hdr,output=str(Path(tmp)/'shot.mp4'),
            spectral_filter='neural' if neural else 'none',
            fusion='pair' if pair else 'off',threads=2,
            fast=True,transport=True,key_step=1,scatter=.004,gain=10,shutter=90,
            samples=4,seed=881,tracer='split3',stream_keys=stream,
            compare_surface=False,dirt=0,scratches=0,cache=None,
            **dict.fromkeys(s.EFFECTS,0.))
        digest=sha256()
        log=io.StringIO()
        start=perf_counter()
        with redirect_stdout(log):
            s.render(args,capture=digest.update)
        elapsed=perf_counter()-start
        stats=json.loads(log.getvalue())
        return dict(wall_s=elapsed,parent_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                    retained_keys=stats['window_peak'] or stats['traced_keys'],
                    rgb_sha256=digest.hexdigest())


def measure(hdr,neural=False,pair=False):
    flags=(['--neural'] if neural else [])+(['--pair'] if pair else [])
    results={mode:json.loads(subprocess.check_output(
        [sys.executable,__file__,hdr,'--trial',mode,*flags])) for mode in ('batch','stream')}
    if results['batch']['rgb_sha256']!=results['stream']['rgb_sha256']:
        raise RuntimeError('RGB mismatch')
    return results


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('hdr')
    parser.add_argument('--trial',choices=['batch','stream'])
    parser.add_argument('--neural',action='store_true')
    parser.add_argument('--pair',action='store_true',help='Use two background samples and two OpenMP threads')
    args=parser.parse_args()
    if args.trial:
        result=trial(args.hdr,args.trial=='stream',args.neural,args.pair)
    else:
        result=measure(args.hdr,args.neural,args.pair)
    print(json.dumps(result,indent=2))
