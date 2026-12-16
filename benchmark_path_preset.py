"""H.264 preview tradeoffs with the same paired background and optical model."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from render_path import render


def measure(hdr,model):
    rows=[]
    with TemporaryDirectory() as tmp:
        for trial in range(3):
            presets=['medium','veryfast','ultrafast']
            for preset in presets[trial:]+presets[:trial]:
                path=Path(tmp)/'test.mp4'
                digest=sha256()
                stats=render(hdr,model,path,projection_mode='pair',capture=digest.update,preset=preset)
                rows.append(dict(preset=preset,seconds=stats['seconds'],size=path.stat().st_size,
                                 rgb_sha256=digest.hexdigest()))
                path.unlink()
    if len({r['rgb_sha256'] for r in rows})!=1:
        raise RuntimeError('Unexpected pre-encode mismatch')
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('hdr')
    parser.add_argument('model')
    print(json.dumps(measure(**vars(parser.parse_args())),indent=2))
