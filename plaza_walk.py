"""A lateral walk through an arcade, camera and perceptual views of the same HDR."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import subprocess

import cv2 as cv
import numpy as np

from night_hdr import Lens, Panorama, develop, optics, soften_boundary, halo

H,W,R=540,960,128
F=480/np.tan(np.deg2rad(42))
WALL,NEAR,RADIUS=12.,2.1,.29
FPS=30


def offset(t):
    return 1.78*np.sin((t-.5)*2.55)


def stone():
    """Fixed grain and horizontal joints in cylindrical surface coordinates."""
    rng=np.random.default_rng(804)
    h,w=1024,1024
    value=np.ones((h,w),'f')
    for size,scale in [(8,.13),(32,.07),(128,.11),(512,.19),(1024,.18)]:
        a=rng.standard_normal((size,size),dtype=np.float32)
        value+=cv.resize(a,(w,h),interpolation=cv.INTER_CUBIC)*scale
    y=np.arange(h)[:,None]
    seam=(y+57)%188
    value*=np.where(seam<3,.16,np.where(seam<6,1.55,1.))
    return np.clip(value,.05,2.)


class Plaza:
    def __init__(self,rgb):
        # Overscan is sampled before translation so that the wall can move into view.
        margin=R+int(np.ceil(1.8*F*4/WALL))+2
        width=W+2*margin
        p=Panorama(rgb,(H+2*R,width),np.rad2deg(2*np.arctan(width/(2*F))))
        yaw,pitch=np.deg2rad([161.,4.75])
        self.plate=(p.background(yaw,pitch)+p.lights(yaw,pitch,0))/p.vignette[:,:,None]
        self.x=np.arange(W+2*R,dtype='f')[None,:]+margin-R
        self.y=np.arange(H+2*R,dtype='f')[:,None]
        self.u=(self.x-margin-(W-1)/2)/F
        self.v=(self.y-R-(H-1)/2)/F
        # Ground and facade meet at the same disparity. Eye height is 1.60 m.
        self.inv_depth=np.maximum(1/WALL,(self.v-.083)/1.6)
        self.map_y=np.broadcast_to(self.y,(H+2*R,W+2*R)).copy()
        self.grain=stone()
        self.falloff=(1+self.u**2+self.v**2)**-2

    def image(self,position):
        mx=(self.x+F*position*self.inv_depth).astype('f')
        frame=cv.remap(self.plate,mx,self.map_y,cv.INTER_LINEAR)
        # Closest approach of rays (position+u*z, z) to a cylindrical column.
        u=self.u[0]
        norm=np.sqrt(1+u*u)
        dist=(position+NEAR*u)/norm
        alpha=np.clip(.5+(RADIUS-np.abs(dist))*F/NEAR,0,1)
        idx=np.flatnonzero(alpha>0)
        if len(idx):
            s=slice(idx[0],idx[-1]+1)
            z=((NEAR-position*u)/(norm*norm)-
               np.sqrt(np.maximum(RADIUS**2-dist**2,0))/norm)[s]
            nx=(position+u[s]*z)/RADIUS
            nz=(NEAR-z)/RADIUS
            angle=np.arctan2(nx,nz)
            tx=np.broadcast_to(512+155*angle,(len(self.y),len(z))).astype('f')
            ty=(512+535*self.v*z).astype('f')
            grain=cv.remap(self.grain,tx,ty,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT)
            light=.018+.18*np.maximum(nx-.48*nz,0)**2+.095*np.maximum(-nx-.37*nz,0)**2
            surface=grain[:,:,None]*light[None,:,None]*np.float32([1.,.75,.49])
            frame[:,s]+=(surface-frame[:,s])*alpha[None,s,None]
        return frame


def ocular(constricted=False):
    """Phenomenological glare model with irregular radial scatter and a soft core."""
    y,x=np.mgrid[-R:R+1,-R:R+1]
    d=np.hypot(x,y)
    phi=np.arctan2(y,x)
    rng=np.random.default_rng(45)
    streaks=np.zeros_like(d)
    for angle in rng.uniform(-np.pi,np.pi,42):
        width=rng.uniform(.012,.055)
        streaks+=rng.uniform(.15,1)*np.exp((np.cos(phi-angle)-1)/(width**2+.55/(d*d+1)))
    wings=(.55+streaks)/(1+(d/5)**2)**1.43
    wings=soften_boundary(np.repeat(wings[:,:,None],3,axis=2))
    sigma=1.12 if constricted else 1.55
    scatter=.036 if constricted else .075
    core=np.exp(-.5*(d/sigma)**2)
    core=np.repeat((core/core.sum())[:,:,None],3,axis=2)
    return ((1-scatter)*core+scatter*wings).astype('f')


class Adaptation:
    def __init__(self):
        self.ev=None

    def update(self,level,dt):
        target=float(np.clip(.52*np.log2(1+level/2.),0,1.65))
        if self.ev is None:
            self.ev=target
        tau=.14 if target>self.ev else .95
        self.ev+=(target-self.ev)*(-np.expm1(-dt/tau))
        return self.ev

    def view(self,linear,gaze,dt):
        ev=self.update(meter_level(linear,gaze),dt)
        return develop(linear,.41*2**(-ev))



class Retina:
    """Quarter-scale history in gaze-relative coordinates, never shifted recursively."""
    def __init__(self):
        self.slow=np.zeros((H//2,W//2,3),'f')
        self.fast=np.zeros_like(self.slow)

    def update(self,linear,gaze,dt):
        small=cv.resize(linear,(W//4,H//4),interpolation=cv.INTER_AREA).astype('f')
        # Saturate the drive so a single HDR texel cannot leave an unbounded trace.
        drive=small/(small+12.)
        dx=(W-gaze[0])/4
        dy=(H-gaze[1])/4
        matrix=np.float32([[1,0,dx],[0,1,dy]])
        stimulus=cv.warpAffine(drive,matrix,(W//2,H//2))
        for state,rise,recovery in ((self.fast,.045,.095),(self.slow,.35,1.15)):
            rate=np.where(stimulus>state,-np.expm1(-dt/rise),-np.expm1(-dt/recovery))
            state+=(stimulus-state)*rate
        def read(state):
            patch=cv.warpAffine(state,matrix,(W//4,H//4),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
            return cv.GaussianBlur(patch,(0,0),1.8)
        slow=read(self.slow)
        trail=np.maximum(read(self.fast)-cv.GaussianBlur(drive,(0,0),1.8),0)
        # Short positive persistence, then reduced sensitivity at the exposed cones.
        gain=2**(-1.25*slow)
        return (cv.resize(gain,(W,H)),cv.resize(.48*trail,(W,H)))


class VisualResponse:
    def __init__(self):
        self.meter=Adaptation()
        self.retina=Retina()
        self.diameter=5.6
        self.signal=None

    def pupil(self,ev,dt):
        if self.signal is None:
            self.signal=ev
        self.signal+=(ev-self.signal)*(-np.expm1(-dt/.115))
        target=5.6*2**(-.32*self.signal)
        tau=.24 if target<self.diameter else 1.1
        self.diameter+=(target-self.diameter)*(-np.expm1(-dt/tau))
        return self.diameter

    def view(self,wide,narrow,gaze,dt):
        ev=self.meter.update(meter_level(wide,gaze),dt)
        d=self.pupil(ev,dt)
        fraction=np.clip((5.6-d)/1.72,0,1)
        image=cv.addWeighted(wide,1-fraction,narrow,fraction,0)
        area=(d/5.6)**2
        gain,trail=self.retina.update(image*area,gaze,dt)
        return develop((image*area+trail)*gain,.41*2**(-.36*ev))


def meter_level(linear,gaze):
    small=cv.resize(linear,(120,68),interpolation=cv.INTER_AREA)
    luma=small@np.array([.213,.715,.072])
    y,x=np.ogrid[:68,:120]
    weight=np.exp(-.5*(((x+.5)*8-gaze[0])**2+((y+.5)*H/68-gaze[1])**2)/58**2)
    return np.sum(luma*weight)/weight.sum()

def fixation(t):
    # Gaze follows the left lamp, then moves toward the paving.
    look=np.clip((t-.52)/.22,0,1)
    rise=np.clip((t-.08)/.18,0,1)
    look=1-rise*rise*(3-2*rise)*(1-look*look*(3-2*look))
    return ((370-offset(t)*F/WALL)*(1-look)+480*look,230+195*look)


def frames(rgb,count=150,samples=4,visual=False):

    scene=Plaza(rgb)
    if visual:
        response=VisualResponse()
        narrow=Lens((H,W),ocular(True))
    else:
        camera=Lens((H,W),optics(7,2.,9.,.007))
    eye=Lens((H,W),ocular())
    adapt=Adaptation()
    for i in range(count):
        t=i/(count-1)
        hdr=np.zeros((H+2*R,W+2*R,3),'f')
        for j in range(samples):
            dt=((j+.5)/samples-.5)*.5/(count-1)
            hdr+=scene.image(offset(t+dt))
        hdr/=samples
        gaze=fixation(t)
        wide=eye.apply(hdr)
        perceived=adapt.view(wide,gaze,1/FPS)
        if visual:
            result=response.view(wide,narrow.apply(hdr),gaze,1/FPS)
            yield perceived,result,response.diameter
        else:
            photo=develop(camera.apply(hdr*scene.falloff[:,:,None]),.22)
            yield photo,perceived,adapt.ev


def render(source,output,compare,visual=False):
    cv.setNumThreads(1)
    a=cv.imread(str(source),cv.IMREAD_UNCHANGED)
    if a is None or a.shape!=(1024,2048,3) or a.dtype!=np.float32:
        raise ValueError('Expected Vignaioli Night 2K HDR')
    with ExitStack() as stack:
        def writer(path,width):
            cmd=['ffmpeg','-loglevel','error','-n','-f','rawvideo','-pix_fmt','bgr24',
                 '-s',f'{width}x{H}','-r',str(FPS),'-i','-','-c:v','libx264','-threads','2',
                 '-crf','13','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
            return stack.enter_context(subprocess.Popen(cmd,stdin=subprocess.PIPE))
        main=writer(output,W)
        side=writer(compare,2*W) if compare else None
        for i,(control,eye,metric) in enumerate(frames(a[:,:,::-1],visual=visual)):
            main.stdin.write(eye)
            if side:
                side.stdin.write(np.hstack((control,eye)))
            if i%15==0 or i==149:
                print(i,'mm' if visual else 'EV',round(metric,3),flush=True)
    if main.returncode or (side and side.returncode):
        raise RuntimeError('Encoding failed')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--visual',action='store_true',help='Model pupil and retinal history. Compare against global adaptation.')
    parser.add_argument('--compare',type=Path)
    render(**vars(parser.parse_args()))
