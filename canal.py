"""Pan through a Poly Haven equirectangular HDR plate, tracking its solar disc."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import subprocess
import numpy as np
import cv2 as cv
from daylight import diffraction, illuminate
from lens import ghost_layer

W,H = 960,540
F = 420.
N = 150
cv.setNumThreads(1)


def camera(i,latitude):
    t = i/(N-1)
    yaw = np.deg2rad(52-101*t+3*np.sin(2*np.pi*t))
    pitch = np.deg2rad(13+5*np.sin(np.pi*t))
    sx = np.cos(latitude)*np.sin(yaw)
    sy = np.sin(latitude)
    sz = np.cos(latitude)*np.cos(yaw)
    depth = sy*np.sin(pitch)+sz*np.cos(pitch)
    source = (W/2+F*sx/depth,H/2-F*(sy*np.cos(pitch)-sz*np.sin(pitch))/depth)
    return yaw,pitch,source,depth


def key(job):
    i,latitude,film = job
    pos = camera(i,latitude)[2]
    # Retain the triplet's reference field mapping for an illustrative ghost pass.
    layer=ghost_layer((H,W),pos,count=98304,bands=9,fstop=11,blades=7,rotation=12,film_nm=film)
    return cv.GaussianBlur(layer,(0,0),7,borderType=cv.BORDER_CONSTANT)


def display(x):
    x=x*.75
    return np.uint8(255*np.clip(x/(1+x),0,1)**(1/2.2))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('hdr')
    parser.add_argument('output')
    parser.add_argument('--film-nm',type=float,help='Compare bare glass to one film of this thickness in nm')
    args=parser.parse_args()
    if args.film_nm is not None and not 0 <= args.film_nm <= 1000:
        parser.error('Film thickness must be in [0,1000] nm')
    hdr=cv.imread(args.hdr,cv.IMREAD_UNCHANGED)[:,:,::-1].copy()
    h,w=hdr.shape[:2]
    sy,sx=np.unravel_index(hdr.max(axis=2).argmax(),(h,w))
    latitude=(.5-(sy+.5)/h)*np.pi
    keys=list(range(0,N,6))+[N-1]
    with ProcessPoolExecutor(4) as pool:
        layers=list(pool.map(key,[(i,latitude,args.film_nm) for i in keys]))
        if args.film_nm is not None:
            bare=list(pool.map(key,[(i,latitude,0.) for i in keys]))
    kernel=diffraction(rotation=12)
    y,x=np.mgrid[:H,:W].astype('f')
    u,v=(x-W/2)/F,(H/2-y)/F
    cmd=['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1920x540',
         '-r','30','-i','-','-c:v','libx264','-crf','14','-pix_fmt','yuv420p',
         '-movflags','+faststart',args.output]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
        for i in range(N):
            yaw,pitch,source,depth=camera(i,latitude)
            forward=np.cos(pitch)-v*np.sin(pitch)
            up=np.sin(pitch)+v*np.cos(pitch)
            mx=sx+(np.arctan2(u,forward)-yaw)*w/(2*np.pi)
            my=h*(.5-np.arctan2(up,np.hypot(u,forward))/np.pi)-.5
            plate=cv.remap(hdr,mx.astype('f'),my.astype('f'),cv.INTER_LINEAR,borderMode=cv.BORDER_WRAP)
            left=display(plate)
            j=min(i//6,len(keys)-2)
            f=(i-keys[j])/(keys[j+1]-keys[j])
            light=cv.addWeighted(layers[j],1-f,layers[j+1],f,0)
            strength=depth**3
            gain=np.float32([1.,.73,.42])*8e6*strength
            light*=gain
            dx,dy=x-source[0],y-source[1]
            r=np.hypot(dx,dy)
            veil=.095*np.exp(-r/200)+.6*np.exp(-r/38)
            common=veil[:,:,None]*np.float32([1.,.72,.39])*strength
            illuminate(common,source,kernel,np.float32([1.,.94,.78])*strength*2e6)
            if args.film_nm is not None:
                untreated=cv.addWeighted(bare[j],1-f,bare[j+1],f,0)
                left=display(plate+common+untreated*gain)
            p.stdin.write(np.hstack((left,display(plate+common+light))))
        p.stdin.close()
        if p.wait():
            raise RuntimeError('Encoding failed')


if __name__=='__main__':
    main()
