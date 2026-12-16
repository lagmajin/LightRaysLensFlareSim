"""Visualize absolute pre-encode differences from benchmark_modes at 16x gain."""
import argparse
from pathlib import Path
import subprocess

import cv2 as cv
import numpy as np

from canal import H,W,N


def render(folder,output):
    def frames(tag):
        return np.memmap(folder/f'check-{tag}.mp4.rgb','uint8','r',shape=(N,H,W,3))
    ref=frames('ref')
    modes={m:frames(m) for m in ('haar','dct','linear','motion')}
    cmd=['ffmpeg','-n','-v','error','-f','rawvideo','-pix_fmt','rgb24',
         '-s',f'{2*W}x{2*H}','-r','30','-i','-','-c:v','libx264','-crf','13',
         '-pix_fmt','yuv420p','-movflags','+faststart',output]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for i in range(N):
            tiles=[]
            for mode,images in modes.items():
                diff=cv.absdiff(ref[i],images[i])
                tile=cv.convertScaleAbs(diff,alpha=16)
                cv.rectangle(tile,(16,16),(374,64),(14,22,35),-1)
                cv.putText(tile,mode.upper()+'   |   ABS ERROR x16',(30,48),
                           cv.FONT_HERSHEY_SIMPLEX,.80,(224,240,255),2,cv.LINE_AA)
                tiles.append(tile)
            proc.stdin.write(np.vstack([np.hstack(tiles[:2]),np.hstack(tiles[2:])]))
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('ffmpeg failed')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('output')
    render(**vars(parser.parse_args()))
