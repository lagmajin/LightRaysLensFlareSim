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


def trial(hdr,stream):
    import sunlight as s
    with TemporaryDirectory() as tmp:
        args=argparse.Namespace(hdr=hdr,output=str(Path(tmp)/'shot.mp4'),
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


def measure(hdr):
    results={mode:json.loads(subprocess.check_output(
        [sys.executable,__file__,hdr,'--trial',mode])) for mode in ('batch','stream')}
    if results['batch']['rgb_sha256']!=results['stream']['rgb_sha256']:
        raise RuntimeError('RGB mismatch')
    return results


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('hdr')
    parser.add_argument('--trial',choices=['batch','stream'])
    args=parser.parse_args()
    print(json.dumps(trial(args.hdr,args.trial=='stream') if args.trial else measure(args.hdr),indent=2))
