"""Five-second rectilinear pan over an original blue-hour waterfront plate."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import subprocess

import cv2 as cv
import numpy as np

from daylight import diffraction,illuminate,ordered_frames
from starburst import soften_boundary

W,H,N=1280,720,150
FOCAL=1540.
# Plate coordinates, relative linear flux and effective emitting-core sigma.
LAMPS=((585,190,7200,1.24),(1192,429,2600,.88),(764,505,560,.65),
       (826,545,330,.56),(297,487,420,1.1),(590,565,165,.65),
       (938,532,90,.52),(957,484,75,.52))


def camera(width,height,t):
    # Rotate the view about the entrance pupil; no translation or inferred depth.
    x,y=width/2,height/2
    pan=.086*np.sin((t-.5)*np.pi)
    tilt=-.032+.004*np.sin(np.pi*t)
    c,s=np.cos(pan),np.sin(pan)
    a,b=np.cos(tilt),np.sin(tilt)
    yaw=np.array([[c,0,s],[0,1,0],[-s,0,c]])
    pitch=np.array([[1,0,0],[0,a,b],[0,-b,a]])
    src=np.array([[FOCAL,0,x],[0,FOCAL,y],[0,0,1]])
    dst=np.array([[FOCAL,0,W/2],[0,FOCAL,H/2],[0,0,1]])
    return dst@pitch.T@yaw.T@np.linalg.inv(src)


class Scene:
    def __init__(self,blades=8,rotation=13.,gain=1.):
        self.image=cv.imread(str(Path(__file__).with_name('examples')/'Promenade.png'))
        self.gain=gain
        kernel=soften_boundary(diffraction(blades,16,5.2,rotation,curvature=.10,tolerance=.85))
        self.kernels=[]
        for _,_,_,sigma in LAMPS:
            core=cv.GaussianBlur(kernel,(0,0),sigma)
            self.kernels.append(.95*core+.05*cv.GaussianBlur(core,(0,0),19))
        self.pos=np.float64([[x,y] for x,y,_,_ in LAMPS])
        self.decode=(np.arange(256,dtype='f')/255)**2.2

    def frame(self,i):
        h,w=self.image.shape[:2]
        t=i/(N-1)
        matrix=camera(w,h,t)
        plate=cv.warpPerspective(self.image,matrix,(W,H),flags=cv.INTER_CUBIC)
        light=np.zeros_like(plate,dtype='f')
        # Shutter integration at subpixel coordinates in the lens frame.
        for dt in (-.1875,-.0625,.0625,.1875):
            transform=camera(w,h,t+dt/(N-1))
            centres=cv.perspectiveTransform(self.pos[None],transform)[0]
            for j,(centre,kernel) in enumerate(zip(centres,self.kernels)):
                rgb=np.float32([1,.67,.34] if j<6 else [.79,.88,1])
                illuminate(light,centre,kernel,rgb*(LAMPS[j][2]*self.gain/4))
        # The plate already contains the visible bulbs. Roll off added radiance
        # against the remaining display headroom; do not grade the surroundings.
        base=self.decode[plate[:,:,::-1]]
        base+=(1-base)*light/(1+light)
        result=np.uint8(255*np.clip(base,0,1)**(1/2.2)+.5)
        return plate[:,:,::-1].copy(),np.ascontiguousarray(result)


def render(folder,**options):
    scene=Scene(**options)
    folder.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        pipes=[]
        for name,width in [('Plate',W),('Night',W),('Compare',2*W)]:
            cmd=['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s',f'{width}x{H}',
                 '-r','30','-i','-','-c:v','libx264','-threads','2','-crf','14','-pix_fmt','yuv420p',
                 '-movflags','+faststart',str(folder/f'Promenade{name}.mp4')]
            pipes.append(stack.enter_context(subprocess.Popen(cmd,stdin=subprocess.PIPE)))
        for a,b in ordered_frames(((i,) for i in range(N)),scene.frame,2):
            for pipe,img in zip(pipes,(a,b,np.hstack((a,b)))):
                pipe.stdin.write(img)
    if any(pipe.returncode for pipe in pipes):
        raise RuntimeError('Encoding failed')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--blades',type=int,default=8)
    parser.add_argument('--rotation',type=float,default=13.)
    parser.add_argument('--gain',type=float,default=1.)
    args=parser.parse_args()
    if not (3<=args.blades<=32 and np.isfinite(args.rotation) and 0<=args.gain<=100):
        parser.error('Invalid lens or gain')
    render(**vars(args))
