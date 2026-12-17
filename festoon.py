"""Near glass lamps and a distant photographed plaza for focus-pull comparisons."""
import argparse
from pathlib import Path
import subprocess

import cv2 as cv
import numpy as np

from night_hdr import Panorama, develop
from rack_focus import W,H,FOCAL,PITCH,NEAR,FAR
from pupil_render import RayScene
from pupil_rays import Prescription

MARGIN=224
SITES={
    'vignaioli_night':(167.,4.,.20),
    'zwinger_night':(222.,6.,.44),
    'modern_buildings_night':(50.,2.,.08),
}


def strand():
    """An opaque braided cable and miniature glass lamps in linear straight RGBA."""
    h,w=H+2*MARGIN,W+2*MARGIN
    foreground=np.zeros((h,w,4),'f')
    def wire(x):
        return 1190-1000*np.cosh((x-395)/1000)
    xx=np.arange(w)-MARGIN
    yy=np.arange(h)[:,None]-MARGIN
    distance=yy-wire(xx)
    for side in [-1,1]:
        r=np.abs(distance-side*1.7*np.sin(.085*xx))
        a=np.clip(2.05-r,0,1)
        value=.024+.16*np.exp(-((r-1.12)/.31)**2)
        foreground[:,:,:3]+=a[:,:,None]*value[:,:,None]*np.array([1.,.69,.44])
        foreground[:,:,3]=np.maximum(foreground[:,:,3],a)
    rng=np.random.default_rng(18)
    for j,x in enumerate(range(-180,W+MARGIN-36,136)):
        y=round(wire(x))
        if y<-MARGIN+45:
            continue
        tx,ty=x+MARGIN,y+MARGIN
        xs=slice(tx-36,tx+36)
        ys=slice(ty-12,ty+99)
        tile=foreground[ys,xs]
        v,u=np.mgrid[-12:99,-36:36].astype('f')
        drop=float(rng.uniform(40,58))
        u+=v*float(rng.uniform(-.09,.09))
        v-=drop
        def over(alpha,rgb):
            alpha=np.clip(alpha,0,1)[:,:,None]
            old=tile[:,:,3:]*(1-alpha)
            new=alpha+old
            tile[:,:,:3]=(old*tile[:,:,:3]+alpha*rgb)/np.maximum(new,1e-8)
            tile[:,:,3:]=new
        tone=np.float32([1.,.46,.135]) if j%3 else np.float32([1.,.73,.39])
        brass=np.float32([1.,.63,.25])
        support=np.clip(2.05-np.abs(u),0,1)*(v<-19)*(yy[ys]-y>=0)
        over(support,.06*brass)
        shade=.065+.64*np.exp(-((u+4)/1.6)**2)+.23*np.exp(-((u-6)/1.8)**2)
        bevel=np.minimum(8.4-np.abs(u),9.5-np.abs(v+20))
        over(bevel+.5,(shade*(.7+.35*np.cos(v*2.))+.45*(np.abs(v+12)<1))[:,:,None]*brass)
        # Glass has a darkened rim and two small reflections. Flux mostly comes
        # from the central emissive wire, so far-defocused bulbs retain pupil detail.
        radius=np.hypot(u,v*.86)
        glass=13.8-radius
        edge=np.exp(-((radius-12.8)/.82)**2)
        spec=8*np.exp(-((u+8)/1.4)**2-((v+6)/4.)**2)+2*np.exp(-((u-10)/1.2)**2-(v/6.)**2)
        over(np.clip(glass+.4,0,1)*(.20+.64*edge),
             (.14+edge*1.45+spec)[:,:,None]*tone)
        filament=np.exp(-.5*(u/1.85)**2-.5*(v/2.45)**2)
        strength=float(rng.uniform(420.,900.))
        over(np.clip(1-radius/13,0,1),(strength*filament+4.2*np.exp(-radius/6.))[:,:,None]*tone)
    return foreground


def setup(source):
    a=cv.imread(str(source),cv.IMREAD_UNCHANGED)
    name=source.stem.removesuffix('_2k')
    if a is None or name not in SITES or a.shape!=(1024,2048,3) or a.dtype!=np.float32:
        raise ValueError('Expected one of the supported 2K HDR panoramas')
    yaw,pitch,exposure=SITES[name]
    f=FOCAL/PITCH
    shape=H+2*MARGIN,W+2*MARGIN
    pano=Panorama(a[:,:,::-1],shape,np.rad2deg(2*np.arctan(shape[1]/(2*f))))
    angles=np.deg2rad([yaw,pitch])
    hdr=pano.background(*angles)+cv.GaussianBlur(pano.lights(*angles,0),(0,0),1.55)
    lights=strand()
    lights[:,:,:3]*=.20
    return RayScene.layered(hdr*exposure,lights,MARGIN)


def pose(t):
    s=np.clip((t-.17)/.64,0,1)
    s=s*s*(3-2*s)
    return 1/((1-s)/NEAR+s/FAR),W/2+138*np.sin(2.25*(.5-t))


def display(linear):
    wings=cv.resize(linear,(W//4,H//4),interpolation=cv.INTER_AREA)
    wings=cv.resize(cv.GaussianBlur(wings,(0,0),4.5),(W,H))
    base=cv.GaussianBlur(linear,(0,0),.72)
    return develop(.988*base+.012*wings,1.)


class Sampling:
    """Separate bright residuals before the shot, not at an animated threshold."""
    def __init__(self,scene,count,base_rays=None,threshold=.4):
        if not isinstance(count,int) or not 16<=count<=1048576:
            raise ValueError('Invalid ray count')
        self.count=count
        self.base_rays=base_rays
        if base_rays is not None:
            if not isinstance(base_rays,int) or not 16<=base_rays<=count:
                raise ValueError('Base ray count must be between 16 and total rays')
            self.low,self.high=scene.split(threshold)
        else:
            self.high=scene

    def linear(self,focus,x,lens,blades=0,fstop=1.2,clip=.62,threads=3,vignette=False):
        kwargs=dict(blades=blades,fstop=fstop,clip=clip,threads=threads,vignette=vignette)
        if self.base_rays is None:
            return self.high.linear(focus,x,lens,self.count,**kwargs)
        low=self.low.linear(focus,x,lens,self.base_rays,**kwargs)
        high=self.high.linear(focus,x,lens,self.count,sparse=True,**kwargs)
        return low+high


def render(source,output,lens,count,blades,fstop,clip,reverse=False,
           base_rays=None,threshold=.4,vignette=False,threads=3):
    cv.setNumThreads(1)
    sampling=Sampling(setup(source),count,base_rays,threshold)
    cmd=['ffmpeg','-loglevel','error','-n','-f','rawvideo','-pix_fmt','bgr24',
         '-s',f'{W}x{H}','-r','30','-i','-','-c:v','libx264','-threads','2',
         '-crf','12','-pix_fmt','yuv420p','-movflags','+faststart',str(output)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as writer:
        for i in range(150):
            focus,_=pose((149-i if reverse else i)/149)
            _,x=pose(i/149)
            image=sampling.linear(focus,x,lens,blades,fstop,clip,vignette=vignette,threads=threads)
            writer.stdin.write(display(image))
    if writer.returncode:
        raise RuntimeError('Encoding failed')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--blades',type=int,default=0)
    parser.add_argument('--fstop',type=float,default=1.2)
    parser.add_argument('--clip',type=float,default=.62)
    parser.add_argument('--rays',type=int,default=4096)
    parser.add_argument('--spherical',type=float,default=620.)
    parser.add_argument('--axial',type=float,default=135.)
    parser.add_argument('--ripple',type=float,default=.24)
    parser.add_argument('--rings',type=float,default=5.)
    parser.add_argument('--reverse',action='store_true',help='Focus from background to foreground')
    parser.add_argument('--base-rays',type=int,help='Lower sampling rate for the dim layer')
    parser.add_argument('--threshold',type=float,default=.4,help='Split level in exposed linear RGB')
    parser.add_argument('--vignette',action='store_true',help='Preserve light loss from mechanical clipping')
    parser.add_argument('--threads',type=int,default=3,help='OpenMP threads for pupil integration (1..64)')
    args=parser.parse_args()
    if not (1<=args.threads<=64 and 16<=args.rays<=1048576 and args.blades in (0,*range(3,33))
            and 1<=args.fstop<=32 and 0<=args.clip<=1):
        parser.error('Invalid pupil settings')
    if args.base_rays is not None and not (16<=args.base_rays<=args.rays and 0<args.threshold<np.inf):
        parser.error('Invalid split threshold or base ray count')
    model=Prescription(args.spherical,args.axial,args.ripple,args.rings)
    render(args.source,args.output,model,args.rays,args.blades,args.fstop,args.clip,
           args.reverse,args.base_rays,args.threshold,args.vignette,args.threads)
