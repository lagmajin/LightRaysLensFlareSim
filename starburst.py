"""Isolate diffraction from a finite HDR source over a five-second pan."""
import argparse
import subprocess

import cv2 as cv
import numpy as np

from canal import F,H,W,N,display
from daylight import diffraction
from sunlight import deposit,disc,integrate_core,separate,halo,shade_halo


def soften_boundary(kernel):
    """Fade the outer quarter of the finite PSF and preserve channel energy."""
    radius=kernel.shape[0]//2
    y,x=np.ogrid[-radius:radius+1,-radius:radius+1]
    t=np.clip(4*np.hypot(x,y)/radius-3,0,1)
    out=kernel*(.5+.5*np.cos(np.pi*t))[:,:,None]
    return (out/out.sum(axis=(0,1))).astype('f')


def develop(linear):
    """Fixed filmic shoulder, with a low-end lift for the shaded buildings."""
    x=linear*np.float32([.126,.12,.11])
    mapped=x*(2.51*x+.03)/(x*(2.43*x+.59)+.14)
    mapped+=.075*(x/(x+.04))*np.maximum(1-mapped,0)
    return np.uint8(255*np.clip(mapped,0,1)**.42)


def clip_pupil(yaw,pitch,latitude):
    """Approximate the off-axis barrel stop in pupil coordinates."""
    z=np.cos(latitude)*np.cos(yaw)
    d=np.sin(latitude)*np.sin(pitch)+z*np.cos(pitch)
    x=np.cos(latitude)*np.sin(yaw)/d
    y=(z*np.sin(pitch)-np.sin(latitude)*np.cos(pitch))/d
    v,u=np.mgrid[:320,:320].astype('f')-159.5
    return np.clip(147.5-np.hypot(u-94*x,v-94*y),0,1)


def pose(t,latitude):
    return np.deg2rad(27-54*t),latitude-np.deg2rad(11+3*np.sin(np.pi*t))


def frames(hdr,blades=8,fstop=16.,pitch=3.,rotation=12.,natural=False,
           curvature=.16,tolerance=.85,scatter=.045):
    sky,(_,sx),latitude,directions=separate(hdr)
    h,w=sky.shape[:2]
    def response(t):
        if not natural:
            return soften_boundary(diffraction(blades,fstop,pitch,rotation))
        mask=clip_pupil(*pose(t,latitude),latitude)
        return soften_boundary(diffraction(blades,fstop,pitch,rotation,
            transmission=mask,curvature=curvature,tolerance=tolerance))
    kernels=[response(t) for t in np.linspace(0,1,7 if natural else 1)]
    wings=halo(420,32)[:,:,0].copy() if natural and scatter else None
    y,x=np.mgrid[:H,:W].astype('f')
    u,v=(x-W/2)/F,(H/2-y)/F
    for frame in range(N):
        base=np.zeros((H,W,3),'f')
        exposures={}
        kernel=kernels[0]
        if natural:
            u_index=frame*(len(kernels)-1)/(N-1)
            j=min(int(u_index),len(kernels)-2)
            f=u_index-j
            kernel=cv.addWeighted(kernels[j],1-f,kernels[j+1],f,0)
        for offset in (-.1875,-.0625,.0625,.1875):
            t=(frame+offset)/(N-1)
            yaw,pitch_angle=pose(t,latitude)
            forward=np.cos(pitch_angle)-v*np.sin(pitch_angle)
            up=np.sin(pitch_angle)+v*np.cos(pitch_angle)
            mx=sx+(np.arctan2(u,forward)-yaw)*w/(2*np.pi)
            my=h*(.5-np.arctan2(up,np.hypot(u,forward))/np.pi)-.5
            base+=cv.remap(sky,mx.astype('f'),my.astype('f'),cv.INTER_LINEAR,borderMode=cv.BORDER_WRAP)
            points=disc(directions,yaw,pitch_angle)
            if wings is not None:
                flux=points[2].sum(axis=0)
                center=np.average(points[:2],axis=1,weights=points[2][:,1])
                shade_halo(base,center,wings,flux*scatter)
            origin=tuple(np.rint([points[0].mean(),points[1].mean()]).astype(int))
            exposures.setdefault(origin,[]).append(points)
        core_fraction=1-scatter if natural else 1.
        sharp=base.copy()
        for parts in exposures.values():
            for points in parts:
                sharp+=deposit((H,W),*points)*core_fraction
        integrate_core(base,kernel,exposures,core_fraction)
        if natural:
            yield develop(sharp/4),develop(base/4)
            continue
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
    p.add_argument('--natural',action='store_true',help='Curved blades, off-axis pupil and filmic response')
    p.add_argument('--curvature',type=float,default=.16)
    p.add_argument('--tolerance',type=float,default=.85)
    p.add_argument('--scatter',type=float,default=.045)
    p.add_argument('--blades',type=int)
    p.add_argument('--fstop',type=float,default=16.)
    p.add_argument('--rotation',type=float,default=12.)
    p.add_argument('--pitch',type=float)
    args=p.parse_args()
    if args.blades is None:
        args.blades=7 if args.natural else 8
    if args.pitch is None:
        args.pitch=7. if args.natural else 3.
    if not all(0<=value<=1 for value in (args.curvature,args.tolerance,args.scatter)):
        p.error('Curvature, tolerance and scatter must be in [0,1]')
    if not (3<=args.blades<=32 and 1<=args.fstop<=64 and .5<=args.pitch<=20 and np.isfinite(args.rotation)):
        p.error('Invalid aperture settings')
    render(**vars(args))
