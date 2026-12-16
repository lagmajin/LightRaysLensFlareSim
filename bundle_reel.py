"""Display pre-encode, per-pixel maximum channel errors at a common scale."""
import subprocess

import cv2 as cv
import numpy as np

from canal import H,N,W


def error_map(ref,estimate):
    delta=cv.absdiff(estimate,ref)
    r,g,b=cv.split(delta)
    peak=cv.max(cv.max(r,g),b)
    return cv.convertScaleAbs(peak,alpha=16)


def reel(folder,output):
    """One pixel per input pixel. All annotations live outside the measurements."""
    tags=['ref','legacy','split3','split3-neural']
    clips=[np.memmap(folder/f'check-{tag}.mp4.rgb','uint8','r',shape=(N,H,W,3)) for tag in tags]
    bar=54
    img=np.zeros((2*(H+bar),2*W,3),np.uint8)
    img[:]=(17,22,32)
    cmd=['ffmpeg','-nostdin','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24',
         '-s',f'{2*W}x{len(img)}','-r','30','-i','-','-c:v','libx264','-crf','12',
         '-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',str(output)]
    labels=['Reference   /   150 keys','26 keys   /   error x16',
            'Split 3   /   error x16','Split 3 + neural   /   error x16']
    for j,label in enumerate(labels):
        x,y=j%2*W,j//2*(H+bar)
        cv.putText(img,label,(x+22,y+36),cv.FONT_HERSHEY_SIMPLEX,.78,
                   (150,225,255) if j else (255,240,205),2,cv.LINE_AA)
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for i,frames in enumerate(zip(*clips)):
            img[:bar,W-150:W]=[17,22,32]
            cv.putText(img,f'{i+1:03d} / {N}',(W-145,35),cv.FONT_HERSHEY_SIMPLEX,
                       .65,(210,220,234),1,cv.LINE_AA)
            for j,frame in enumerate(frames):
                x,y=j%2*W,j//2*(H+bar)+bar
                tile=img[y:y+H,x:x+W]
                if j:
                    tile[:]=error_map(frames[0],frame)[:,:,None]
                else:
                    tile[:]=frame
            proc.stdin.write(img)
    if proc.returncode:
        raise RuntimeError('Could not encode comparison')
