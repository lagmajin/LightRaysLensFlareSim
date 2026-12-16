"""Time complete daylight renders and verify identical MP4 bytes."""
import argparse
import hashlib
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source')
    parser.add_argument('--workers', nargs='+', type=int, default=[1, 2, 4])
    parser.add_argument('--repeat', type=int, default=3)
    args = parser.parse_args()
    if min(args.repeat, *args.workers) < 1:
        parser.error('Positive counts required')
    renderer = Path(__file__).with_name('daylight.py')
    timings = {n: [] for n in args.workers}
    reference = None
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(args.repeat):
            order = args.workers if i % 2 == 0 else reversed(args.workers)
            for n in order:
                path = Path(tmp) / 'render.mp4'
                start = time.perf_counter()
                subprocess.run([sys.executable, renderer, args.source, path,
                                '--workers', str(n)], check=True)
                timings[n].append(time.perf_counter()-start)
                with path.open('rb') as stream:
                    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
                if reference is not None and digest != reference:
                    raise RuntimeError(f'Output mismatch for {n} workers')
                reference = digest
                path.unlink()
    print('Matching SHA-256:', reference)
    for n, samples in timings.items():
        print(f'{n} workers, median {median(samples):.3f}s')


if __name__ == '__main__':
    main()
