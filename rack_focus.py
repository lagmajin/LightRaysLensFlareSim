"""Finite aperture focus pull through a near occluder on an HDR plate."""
import argparse
import ctypes as ct
from pathlib import Path
import subprocess
import cv2 as cv
import numpy as np

from night_hdr import Panorama, develop
from plaza_walk import stone

W,H,PAD,POST=960,540,96,136
NEAR,FAR=.42,12.
FOCAL=.035
PITCH=.036/W


def radius(distance,focus,fstop):
    """Signed blur radius in output pixels, all distances in metres."""
    return FOCAL**2*(1-focus/distance)/(2*fstop*(focus-FOCAL)*PITCH)


def aperture(n,blades,rotation):
    t=(np.arange(n)+.5)*2/n-1
    high=np.sqrt(1-t*t)
    low=-high
    if blades:
        for theta in np.arange(blades)*2*np.pi/blades+np.deg2rad(rotation):
            k=np.cos(np.pi/blades)-np.cos(theta)*t
            if abs(np.sin(theta))<1e-9:
                high[k<0]=-2
            elif np.sin(theta)>0:
                high=np.minimum(high,k/np.sin(theta))
            else:
                low=np.maximum(low,k/np.sin(theta))
    return np.ascontiguousarray(np.column_stack((low,high)))


def integral(a):
    b=np.zeros((a.shape[1],a.shape[0]+1,3),'d')
    np.cumsum(a.transpose(1,0,2),axis=1,dtype='d',out=b[:,1:])
    return b


def brass():
    """Engraved trim and patina, static in the local coordinates of the post."""
    h=H+2*PAD
    y,x=np.mgrid[:h,:POST]
    angle=np.arcsin((x+.5)*2/POST-1)
    grain=stone()[:h,:POST]
    light=.07+.28*(angle+.6)**2+.32*np.exp(-((angle+.7)/.13)**2)
    light+=1.6*np.exp(-((angle-.85)/.06)**2)
    trim=np.minimum(abs(y-226),abs(y-484))
    line=np.exp(-((trim-18)/1.6)**2)+.4*np.exp(-((trim-23)/1.2)**2)
    engraving=np.abs(np.sin(angle*9)+np.cos((y-355)*.12))
    line+=.65*np.exp(-(engraving/.16)**2)*(trim<13)
    value=grain*light*(.42+line*3.5)
    rgb=value[:,:,None]*[1.,.64,.29]
    return np.pad(rgb,((0,0),(1,2),(0,0)),mode='edge')


class Rack:
    def __init__(self,rgb,center,exposure,blades=0,rotation=12.,strips=112):
        if not 16<=strips<=2048 or blades not in (0,*range(3,33)) or not np.isfinite(rotation):
            raise ValueError('Invalid pupil')
        self.bounds=aperture(strips,blades,rotation)
        self.exposure=exposure
        f=FOCAL/PITCH
        pano=Panorama(rgb,(H+2*PAD,W+2*PAD),np.rad2deg(2*np.arctan((W/2+PAD)/f)))
        angles=np.deg2rad(center)
        # Reconstruct the finite projected HDR texel before geometric defocus.
        sky=pano.background(*angles)
        lights=cv.GaussianBlur(pano.lights(*angles,0),(0,0),1.55)
        self.far=integral(sky+lights)
        self.near=integral(brass())
        self.fn=ct.CDLL(str(Path(__file__).with_name('bokeh.so'))).bokeh
        self.fn.restype=None
        self.fn.argtypes=[ct.c_void_p]*3+[ct.c_int]*4+[ct.c_double]*4+[ct.c_void_p,ct.c_int,ct.c_double,ct.c_int]

    def linear(self,focus,center,fstop=1.2,clip=.62,threads=3):
        if not (NEAR<=focus<=FAR and 1<=fstop<=32 and 0<=clip<=1
                and 1<=threads<=64 and -W<=center<=2*W):
            raise ValueError('Outside supported shot geometry')
        shift=(center-W/2)*NEAR/FAR
        rf,rn=[radius(z,focus,fstop) for z in (FAR,NEAR)]
        # Keep a small pixel footprint at the conjugate plane.
        rf=max(.01,rf)
        rn=min(-.01,rn)
        if max(abs(shift)+rf,-rn)+2>=PAD:
            raise ValueError('Insufficient border')
        out=np.empty((H,W,3),'f')
        self.fn(self.far.ctypes.data,self.near.ctypes.data,out.ctypes.data,W,H,PAD,POST,
                center,-shift,rf,rn,self.bounds.ctypes.data,len(self.bounds),clip,threads)
        return out

    def frame(self,focus,center,fstop=1.2,clip=.62):
        a=self.linear(focus,center,fstop,clip)
        return develop(cv.GaussianBlur(a,(0,0),.72),self.exposure)


def shot(t):
    # Constant framing, interpolate in diopters so the signed CoC moves smoothly.
    s=np.clip((t-.2)/.59,0,1)
    s=s*s*(3-2*s)
    return 1/((1-s)/NEAR+s/FAR),590-420*t


def render(args):
    cv.setNumThreads(1)
    a=cv.imread(str(args.source),cv.IMREAD_UNCHANGED)
    if a is None or a.shape!=(1024,2048,3) or a.dtype!=np.float32:
        raise ValueError('Expected Zwinger Night 2K HDR')
    rack=Rack(a[:,:,::-1],(222.,6.),.45,args.blades,args.rotation,args.strips)
    cmd=['ffmpeg','-loglevel','error','-n','-f','rawvideo','-pix_fmt','bgr24',
         '-s',f'{W}x{H}','-r','30','-i','-','-c:v','libx264','-threads','2',
         '-crf','12','-pix_fmt','yuv420p','-movflags','+faststart',str(args.output)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as writer:
        for i in range(150):
            writer.stdin.write(rack.frame(*shot(i/149),args.fstop,args.clip))
    if writer.returncode:
        raise RuntimeError('Encoding failed')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--blades',type=int,default=0,help='0 for round, or 3 to 32')
    parser.add_argument('--rotation',type=float,default=12.)
    parser.add_argument('--fstop',type=float,default=1.2)
    parser.add_argument('--clip',type=float,default=.62)
    parser.add_argument('--strips',type=int,default=112)
    args=parser.parse_args()
    if not (1<=args.fstop<=32 and 0<=args.clip<=1):
        parser.error('Expected fstop 1..32 and clip 0..1')
    render(args)
