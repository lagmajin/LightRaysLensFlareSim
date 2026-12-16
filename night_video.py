"""Track bright compact sources in decoded SDR video and add diffraction."""
import argparse
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
import subprocess

import cv2 as cv
import numpy as np

from daylight import illuminate
from night_optics import VideoField,extended_source,STYLES,aperture,reflection_field

cv.setNumThreads(1)


def detect(frame,threshold=236,*,extent=False):
    h,w=frame.shape[:2]
    scale=h/720
    gray=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
    _,labels,stats,_=cv.connectedComponentsWithStats((gray>=threshold-14).astype('B'))
    candidates=[]
    for j in np.argsort(-stats[:,4]):
        x,y,bw,bh,area=map(int,stats[j])
        if not j or area<max(3,5*scale**2) or area>2000*scale**2 or max(bw,bh)>6*min(bw,bh):
            continue
        roi=np.s_[y:y+bh,x:x+bw]
        weight=np.clip((gray[roi].astype('f')-threshold+14)/(269-threshold),0,1)**3
        weight*=labels[roi]==j
        mass=float(weight.sum())
        if mass<2*scale**2 or gray[roi][weight>0].max()<threshold:
            continue
        m=cv.moments(weight)
        pos=np.array([x+m['m10']/mass,y+m['m01']/mass])
        pad=max(3,round(np.sqrt(area)*.45))
        patch=frame[max(y-pad,0):y+bh+pad,max(x-pad,0):x+bw+pad,::-1]
        color=patch.mean(axis=(0,1))
        contrast=max(0,1-color.mean()/225)
        tint=(color/max(color.max(),1))**1.7
        power=mass**.82*contrast**2*min(1.,3*min(bw,bh)/max(bw,bh))**2
        if power>.55*scale**1.64:
            item=(pos,power,tint)
            if extent:
                spread=np.sqrt(np.maximum([m['mu20'],m['mu02']],0)/mass)
                item+=(spread,)
            candidates.append(item)
    return sorted(candidates,key=lambda item:-item[1])[:64]


@dataclass
class Track:
    pos: np.ndarray
    power: float
    tint: np.ndarray
    velocity: np.ndarray
    age: int=1
    spread: np.ndarray | None=None


class Tracker:
    def __init__(self):
        self.tracks=[]
        self.previous=None

    def update(self,frame,threshold=236):
        small=cv.resize(frame,(32,18),interpolation=cv.INTER_AREA)
        start=self.previous is None or cv.absdiff(small,self.previous).mean()>38
        self.previous=small
        if start:
            self.tracks=[]
        detected=detect(frame,threshold,extent=True)
        pairs=[]
        for i,t in enumerate(self.tracks):
            for j,(p,power,_,spread) in enumerate(detected):
                distance=np.linalg.norm(t.pos+t.velocity-p)
                ratio=abs(np.log(power/t.power))
                if distance<max(5,14*frame.shape[0]/720) and ratio<2:
                    pairs.append((distance+3*ratio,i,j))
        matched={}
        used=set()
        for _,i,j in sorted(pairs):
            if i not in used and j not in matched:
                used.add(i)
                matched[j]=self.tracks[i]
        out=[]
        for j,(p,power,tint,spread) in enumerate(detected):
            if j in matched:
                t=matched[j]
                delta=p-t.pos-t.velocity
                t.pos=t.pos+t.velocity+.75*delta
                t.velocity+=.35*delta
                t.power+=.20*(power-t.power)
                t.tint+=.20*(tint-t.tint)
                t.spread+=.20*(spread-t.spread)
                t.age+=1
            else:
                if power<1.4*(frame.shape[0]/720)**1.64:
                    continue
                t=Track(p,power,tint,np.zeros(2),4 if start else 1,spread)
            out.append(t)
        # Do not extrapolate light onto a new occluder.
        self.tracks=out
        return out


class Night:
    def __init__(self,blades=8,rotation=13.,gain=1.,threshold=236,style="custom",ghost=0.,veil=0.,finite=False,field=None):
        self.finite=finite
        self.tracker=Tracker()
        self.gain=gain
        self.threshold=threshold
        self.blades,self.rotation,self.kernel=aperture(style,blades,rotation)
        self.field=VideoField(style,self.blades,rotation,field) if field is not None else None
        self.ghost,self.veil=ghost,veil
        if ghost:
            from bundle_trace import library
            library()
        self.decode=(np.arange(256,dtype='f')/255)**2.2

    def apply(self,frame):
        tracks=self.tracker.update(frame,self.threshold)
        return self.compose(frame,tracks)

    def compose(self,frame,tracks):
        if not tracks or not (self.gain or self.ghost or self.veil):
            return frame
        if self.ghost or self.veil:
            light=reflection_field(frame.shape[:2],tracks,self.blades,self.rotation,self.ghost,self.veil)
        else:
            light=np.zeros(frame.shape,'f')
        for t in (tracks if self.gain else ()):
            exposure=145*self.gain*t.power*min(1,t.age/4)**2
            kernel=self.field.lookup(frame.shape[:2],t.pos) if self.field else self.kernel
            if self.finite and t.spread is not None:
                kernel=extended_source(kernel,t.spread)
            illuminate(light,t.pos,kernel,t.tint*exposure)
        base=self.decode[frame[:,:,::-1]]
        base+=(1-base)*light/(1+light)
        return np.ascontiguousarray(np.uint8(255*np.clip(base,0,1)**(1/2.2)+.5)[:,:,::-1])


def render(source,output,compare=None,**options):
    engine=Night(**options)
    with ExitStack() as stack:
        cap=cv.VideoCapture(str(source))
        stack.callback(cap.release)
        ok,frame=cap.read()
        fps=cap.get(cv.CAP_PROP_FPS)
        if not ok or not np.isfinite(fps) or fps<=0:
            raise ValueError('Expected a readable video with known frame rate')
        h,w=frame.shape[:2]
        if w%2 or h%2:
            raise ValueError('Expected even video dimensions')
        pipes=[]
        for path,width in [(output,w),(compare,w*2)]:
            if path is None:
                continue
            cmd=['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24',
                 '-s',f'{width}x{h}','-r',str(fps),'-i','-','-c:v','libx264','-threads','2',
                 '-crf','14','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
            pipes.append(stack.enter_context(subprocess.Popen(cmd,stdin=subprocess.PIPE)))
        while ok:
            result=engine.apply(frame)
            pipes[0].stdin.write(result)
            if compare:
                pipes[1].stdin.write(np.hstack((frame,result)))
            ok,frame=cap.read()
    if any(p.returncode for p in pipes):
        raise RuntimeError('Encoding failed')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--compare',type=Path)
    parser.add_argument('--field',type=int,choices=(3,5,9))
    parser.add_argument('--finite',action='store_true')
    parser.add_argument('--gain',type=float,default=1.)
    parser.add_argument('--threshold',type=int,choices=range(150,256),metavar='150..255',default=236)
    parser.add_argument('--style',choices=STYLES,default='custom')
    parser.add_argument('--ghost',type=float,default=0.)
    parser.add_argument('--veil',type=float,default=0.)
    parser.add_argument('--blades',type=int,default=8)
    parser.add_argument('--rotation',type=float,default=13.)
    args=parser.parse_args()
    if not (0<=args.ghost<=100 and 0<=args.veil<=100 and 0<=args.gain<=100 and 3<=args.blades<=32 and np.isfinite(args.rotation)):
        parser.error('Invalid lens settings')
    render(**vars(args))
