"""Two virtual dolly shots with layered geometry, animated occlusion and rain."""
import argparse
import subprocess
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from daylight import diffraction, illuminate, ordered_frames
from wear import LensSurface

cv.setNumThreads(1)
W,H=1080,540
N=150


def canopy():
    # Foreground plane at z=2 m. Draw branches and tapered leaves into RGBA.
    rng=np.random.default_rng(19)
    a=np.zeros((410,1780,4),'f')
    for root in [365,830,1410]:
        for branch in range(6):
            x0=root+rng.uniform(-94,94)
            dx=rng.uniform(-120,120)
            length=rng.uniform(70,235)
            path=[]
            for t in np.linspace(0,1,28):
                x=x0+dx*t+30*np.sin(t*2.7)
                y=-12+length*t
                path.append((int(x),int(y)))
                if t<.1:
                    continue
                theta=rng.uniform(-.5,.5)+(.42 if len(path)%2 else 2.72)
                size=rng.uniform(16,58)
                pts=np.array([[0,0],[.25,-.14],[.62,-.16],[1,0],[.58,.15],[.25,.13]])
                mat=np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])
                color=rng.uniform(.25,1)
                cv.fillConvexPoly(a,np.int32(pts@mat*size+[x,y]),(.022*color,.070*color,.008*color,.975))
            cv.polylines(a,[np.int32(path)],False,(.012,.014,.005,1),3)
    return cv.GaussianBlur(a,(0,0),4)


def glint(img,center,power,tint):
    x,y=center
    r=320
    a,b=max(0,int(x)-r),min(W,int(x)+r)
    d,e=max(0,int(y)-r),min(H,int(y)+r)
    if a>=b or d>=e:
        return
    v,u=np.ogrid[d:e,a:b]
    q=(u.astype('f')-x)**2+(v.astype('f')-y)**2
    weight=power*np.maximum(0,1-q/r**2)**2/(1+q/1600)
    img[d:e,a:b]+=weight[:,:,None]*tint


class Shot:
    def __init__(self,night):
        self.night=night
        plate=cv.imread(str(Path(__file__).parent/'examples/Plates.png'))
        self.base=np.array_split(plate,2)[int(night)]
        self.decode=(np.arange(256,dtype='f')/255)**2.2
        # Smooth highlight shoulder, tabulated once rather than per pixel.
        v=np.arange(65536,dtype='f')/8192
        shoulder=np.minimum(v,.76)+.24*(1-np.exp(-np.maximum(0,v-.76)/.24))
        self.encode=np.uint8(255*shoulder**(1/2.2)+.5)
        self.kernel=diffraction(blades=6 if night else 7,rotation=10)
        self.x,self.y=np.meshgrid(np.arange(W,dtype='f'),np.arange(H,dtype='f'))
        self.fore=None if night else canopy()
        self.lens=LensSurface((H,W),164) if night else None
        self.seeds=np.random.default_rng(432).random((226,5))
        # Rays at 1/4 resolution intersect two street walls, ground and far plane.
        self.u,self.v=np.meshgrid(np.arange(2,W,4,dtype='f')-W/2,
                                  np.arange(2,H,4,dtype='f')-H/2)
        self.lights=([(569,69,6800,[1,.63,.29]),(643,303,680,[.12,.65,1]),
                      (1009,315,410,[1,.12,.04]),(815,341,220,[1,.42,.18])]
                     if night else [(1026,75,115000,[1,.78,.4])])

    def frame(self,i):
        t=i/(N-1)
        # Camera centre in metres, 820 px focal length.
        cx=(t-.5)*(.48 if self.night else 1.44)
        cz=t*(1.1 if self.night else .76)
        px,py=(672,391) if self.night else (659,398)
        pan=(t-.5)*(57 if self.night else 85)
        u=self.u+627-px+pan
        v=self.v+313-py+2*np.sin(10*t)
        invz=np.maximum(1/(55-cz),v/(820*1.55))
        if self.night:
            invz=np.maximum(invz,abs(u)/(820*(2.55-np.sign(u)*cx)))
        mx=px+(u+cx*820*invz)/(1+cz*invz)
        my=py+v/(1+cz*invz)
        if self.night:
            # Projected elliptical wave fronts from a few last raindrops.
            for x,y,z,q,_ in self.seeds[:52]:
                age=(t*3+z)%1
                gx,gy=round(31+x*207),round(102+y*34)
                sl=np.s_[gy-10:gy+11,gx-30:gx+31]
                r=np.hypot(self.u[sl]/4+134.5-gx,(self.v[sl]/4+67-gy)*3.8)
                my[sl]+=np.sin(r*2-age*35)*np.exp(-((r-26*age)/3)**2)*7*(1-age)
            road=np.clip((my-410)/180,0,1)
            my+=road*1.9*np.sin(self.u*.1+3*np.cos(self.v*.4+12*t)+18*t)
        mapping=cv.resize(cv.merge((mx,my)).astype("f"),(W,H))
        plate=cv.remap(self.base,mapping,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT)
        img=self.decode[cv.cvtColor(plate,cv.COLOR_BGR2RGB)]
        if not self.night:
            # Direct sky at infinity. Translate nearby leaves much faster.
            mat=np.float32([[1,0,-350-cx*410-pan+9*np.sin(9*t)],[0,1,-34+7*np.cos(11*t)]])
            branch=cv.warpAffine(self.fore,mat,(W,H))
            img*=1-branch[:,:,3:4]
            img+=branch[:,:,:3]
        for n,(lx,ly,power,color) in enumerate(self.lights):
            z=max((820*2.55)/max(abs(lx-px),1),4) if self.night else 55
            if self.night and n==0:
                z=820*2.55/abs(lx-px)
            x=px+((lx-px)*z-cx*820)/(z-cz)-pan-87
            y=py+(ly-py)*z/(z-cz)-43-2*np.sin(10*t)
            tint=np.float32(color)
            visible=1.
            if not self.night:
                block=cv.getRectSubPix(branch[:,:,3],(25,25),(float(x),float(y)))
                visible=float(1-block.mean())
            illuminate(img,(x,y),self.kernel,tint*(power*visible))
            glint(img,(x,y),(.24 if not n else .065)*visible,tint)
            if n==0:
                for factor,r,col in [(1.32,24,[.14,.6,.67]),(1.65,51,[.29,.28,.6]),
                                      (.55,10,[.9,.44,.09]),(1.86,77,[.53,.17,.055])]:
                    ax=x+factor*(W/2-x)
                    ay=y+factor*(H/2-y)
                    self.disc(img,ax,ay,r,np.float32(col)*visible*.055)
                if self.night:
                    line=.125*np.exp(-abs(self.y-y)/1.55-abs(self.x-x)/265)
                    img+=line[:,:,None]*np.float32([.26,.55,1])
                    img=self.lens.shade(img,(x,y),.6,0,(0,0,.46,.065,0))
        for a,b,z,q,s in self.seeds:
            depth=2+z*11
            x=int(a*1300-90-pan-cx*820/depth+14*np.sin(6*t+q*12))
            if self.night:
                y=int((b*700+t*(930+420*q))%700)-80
                if 0<=x<W and 0<=y<H:
                    img[y:y+int(3+s*9),x]+=np.float32([.028,.037,.045])*q
            else:
                y=int(b*580-20-34*t+10*np.sin(q*12+5*t))
                strength=visible*.7*np.exp(-((x-810)**2+(y-190)**2)/135000)
                self.disc(img,x,y,1+3*s**4,np.float32([1,.82,.33])*strength*q)
        return self.encode[np.clip(img*8192,0,65535).astype(np.uint16)]

    @staticmethod
    def disc(img,x,y,r,tint):
        a,b=max(0,int(x-r-1)),min(W,int(x+r+2))
        d,e=max(0,int(y-r-1)),min(H,int(y+r+2))
        if a>=b or d>=e:
            return
        v,u=np.ogrid[d:e,a:b]
        q=((u-x)**2+(v-y)**2)/r**2
        img[d:e,a:b]+=np.float32(np.maximum(0,1-q)**2)[:,:,None]*tint


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('scene',choices=['forest','tokyo'])
    parser.add_argument('output')
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    start=perf_counter()
    shot=Shot(args.scene=='tokyo')
    with subprocess.Popen(['ffmpeg','-n','-v','error','-f','rawvideo','-pix_fmt','rgb24',
          '-s',f'{W}x{H}','-r','30','-i','-','-c:v','libx264','-crf','14',
          '-pix_fmt','yuv420p','-movflags','+faststart',args.output],stdin=subprocess.PIPE) as p:
        for frame in ordered_frames(((i,) for i in range(N)),shot.frame,args.workers):
            p.stdin.write(frame)
        p.stdin.close()
        if p.wait():
            raise RuntimeError('Encoder failed')
    print(args.scene,perf_counter()-start)
