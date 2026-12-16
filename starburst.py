"""Isolate diffraction from a finite HDR source over a five-second pan."""
import argparse
import subprocess

import cv2 as cv
import numpy as np

from canal import F,H,W,N,display
from daylight import diffraction
from sunlight import deposit,disc,integrate_core,separate


def soften_boundary(kernel):
    """Fade the outer quarter of the finite PSF and preserve channel energy."""
    radius=kernel.shape[0]//2
    y,x=np.ogrid[-radius:radius+1,-radius:radius+1]
    t=np.clip(4*np.hypot(x,y)/radius-3,0,1)
    out=kernel*(.5+.5*np.cos(np.pi*t))[:,:,None]
    return (out/out.sum(axis=(0,1))).astype('f')


def frames(hdr,blades=8,fstop=16.,pitch=3.,rotation=12.):
    sky,(_,sx),latitude,directions=separate(hdr)
    h,w=sky.shape[:2]
    kernel=soften_boundary(diffraction(blades,fstop,pitch,rotation))
    y,x=np.mgrid[:H,:W].astype('f')
    u,v=(x-W/2)/F,(H/2-y)/F
    for frame in range(N):
        base=np.zeros((H,W,3),'f')
        exposures={}
        for offset in (-.1875,-.0625,.0625,.1875):
            t=(frame+offset)/(N-1)
            yaw=np.deg2rad(27-54*t)
            pitch_angle=latitude-np.deg2rad(11+3*np.sin(np.pi*t))
            forward=np.cos(pitch_angle)-v*np.sin(pitch_angle)
            up=np.sin(pitch_angle)+v*np.cos(pitch_angle)
            mx=sx+(np.arctan2(u,forward)-yaw)*w/(2*np.pi)
            my=h*(.5-np.arctan2(up,np.hypot(u,forward))/np.pi)-.5
            base+=cv.remap(sky,mx.astype('f'),my.astype('f'),cv.INTER_LINEAR,borderMode=cv.BORDER_WRAP)
            points=disc(directions,yaw,pitch_angle)
            origin=tuple(np.rint([points[0].mean(),points[1].mean()]).astype(int))
            exposures.setdefault(origin,[]).append(points)
        sharp=base.copy()
        for parts in exposures.values():
            for points in parts:
                sharp+=deposit((H,W),*points)
        integrate_core(base,kernel,exposures,1.)
        yield display(sharp/8),display(base/8)  # Four shutter samples at -1 EV.


def render(hdr,output,compare=False,**options):
    image=cv.imread(hdr,cv.IMREAD_UNCHANGED)
    if image is None or image.dtype!=np.float32 or image.ndim!=3 or image.shape[2]!=3:
        raise ValueError('Expected a float RGB panorama')
    cmd=['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24',
         '-s',f'{W*(2 if compare else 1)}x{H}','-r','30','-i','-',
         '-c:v','libx264','-crf','13','-pix_fmt','yuv420p','-movflags','+faststart',output]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for before,after in frames(image[:,:,::-1],**options):
            proc.stdin.write(np.hstack((before,after)) if compare else after)
    if proc.returncode:
        raise RuntimeError('Video encoding failed')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('hdr')
    p.add_argument('output')
    p.add_argument('--compare',action='store_true')
    p.add_argument('--blades',type=int,default=8)
    p.add_argument('--fstop',type=float,default=16.)
    p.add_argument('--rotation',type=float,default=12.)
    p.add_argument('--pitch',type=float,default=3.)
    args=p.parse_args()
    if not (3<=args.blades<=32 and 1<=args.fstop<=64 and .5<=args.pitch<=20 and np.isfinite(args.rotation)):
        p.error('Invalid aperture settings')
    render(**vars(args))
