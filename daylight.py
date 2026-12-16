"""Daylight macro compositing. Coordinates refer to the uncropped plate."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from time import perf_counter
from fractions import Fraction
import subprocess
import cv2 as cv
import numpy as np

cv.setNumThreads(2)
rng = np.random.default_rng(881)
sun = np.array([1., .68, .32], np.float32)
white = np.array([1., .94, .82], np.float32)


def pupil_intensity(pupil,size):
    """Centered intensity for a real pupil on an even padded FFT grid."""
    if size%2 or not np.isrealobj(pupil):
        raise ValueError('Expected even FFT size and real pupil')
    # Only nonzero pupil rows need a horizontal FFT. Real input implies
    # I(-u,-v) = I(u,v), including for asymmetric dirt and odd blade counts.
    rows = np.fft.rfft(pupil,n=size,axis=1)
    half = (abs(np.fft.fft(rows,n=size,axis=0))**2).astype('f')
    half = np.fft.fftshift(half,axes=0)
    psf = np.empty((size,size),'f')
    psf[:,size//2:] = half[:,:-1]
    psf[0,:size//2] = half[0,:0:-1]
    psf[1:,:size//2] = half[:0:-1,:0:-1]
    return psf


def blade_pupil(blades,rotation,curvature,tolerance):
    """Area-sampled aperture in lens coordinates, with equivalent diameter 256."""
    diameter=256
    # Regular polygon with the same area as a circular aperture of diameter D.
    apothem = diameter/2*np.sqrt(np.pi/(blades*np.tan(np.pi/blades)))
    grid = (np.arange(320*4,dtype='f')+.5)/4-160
    inside = np.ones((grid.size,grid.size),bool)
    if not (0<=curvature<=1 and 0<=tolerance<=1):
        raise ValueError('Blade curvature and tolerance must be in [0,1]')
    # Manufacturing offsets stay fixed in lens coordinates over the entire shot.
    offsets=np.random.default_rng(419).uniform(-1,1,(blades,3))*tolerance
    for i,(tilt,shift,bend) in enumerate(offsets):
        angle=i*2*np.pi/blades+np.deg2rad(rotation+tilt*.65)
        normal=grid[None,:]*np.cos(angle)+grid[:,None]*np.sin(angle)
        edge=apothem*(1+.004*shift)
        if curvature:
            tangent=grid[:,None]*np.cos(angle)-grid[None,:]*np.sin(angle)
            # Parabolic approximation of an inward-curving blade edge.
            k=curvature*(1+.45*bend)
            normal+=.5*k*(tangent**2-(apothem*np.tan(np.pi/blades))**2/3)/apothem
        inside &= normal<=edge
    pupil = inside.reshape(320,4,320,4).mean(axis=(1,3)).astype('f')
    return pupil


def diffraction(blades=7, fstop=11., pitch=4., rotation=0., wavelengths=range(400,721,10), *, transmission=None, curvature=0., tolerance=0.):
    """Fraunhofer PSF, equivalent-area pupil diameter D, pixel pitch in µm."""
    size, diameter = 2048, 256
    pupil=blade_pupil(blades,rotation,curvature,tolerance)
    if transmission is not None:
        pupil *= transmission
    psf = pupil_intensity(pupil,size)
    return detector_spectrum(((nm,psf) for nm in wavelengths),fstop,pitch,size,diameter)


def detector_spectrum(bands,fstop,pitch,size,diameter):
    """Integrate (wavelength, centered intensity) pairs on a common sensor."""
    # Detector coordinates in pixels. Integrate subpixels before mixing bands.
    axis = (np.arange(257*4,dtype='f')+.5)/4-128.5
    spectrum = np.zeros((257,257,3))
    for nm,psf in bands:
        step = float(nm)*.001*fstop/pitch*diameter/size
        x,y = np.meshgrid(size/2+axis/step,size/2+axis/step)
        mono = cv.remap(psf,x,y,cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT)
        mono = cv.resize(mono,(257,257),interpolation=cv.INTER_AREA)
        weights = np.exp(-.5*((nm-np.array([610,545,475]))/49)**2)
        spectrum += (mono/mono.sum())[:,:,None]*weights
    return (spectrum/spectrum.sum(axis=(0,1))).astype('f')


def illuminate(layer,center,kernel,flux):
    """Shift the PSF without scaling it. Off-sensor light is lost."""
    x,y = center
    r = kernel.shape[0]//2
    a,b = max(0,int(x)-r-1),min(layer.shape[1],int(x)+r+3)
    d,e = max(0,int(y)-r-1),min(layer.shape[0],int(y)+r+3)
    if a<b and d<e:
        shift = np.float32([[1,0,x-a-r],[0,1,y-d-r]])
        layer[d:e,a:b] += cv.warpAffine(kernel,shift,(b-a,e-d))*flux


def spot(layer, xy, radius, tint, kind='disc'):
    x,y = xy
    h,w = layer.shape[:2]
    r = radius*w/960
    a,b = max(0,int(x-r-2)), min(w,int(x+r+3))
    d,e = max(0,int(y-r-2)), min(h,int(y+r+3))
    if a>=b or d>=e:
        return
    u,v = np.meshgrid((np.arange(a,b,dtype='f')-x)/r,(np.arange(d,e,dtype='f')-y)/r)
    q = u*u+v*v
    if kind=='glow':
        weight = np.maximum(1-q,0)**3
    else:
        # Exit pupil clipped by the barrel towards the image corners.
        k = np.maximum(q,(u+.62*(x/w-.5))**2+(v+.45*(y/h-.5))**2)
        weight = np.clip((1-k)*min(9,r/2),0,1)*(.48+.84*np.exp(-100*(k-.84)**2))
    layer[d:e,a:b] += weight[:,:,None]*tint


def track_glint(frame, args, previous):
    h,w = frame.shape[:2]
    scale = w/960
    # Measure the local specular centroid and taper it as the reflection fades.
    gx,gy = args.glint
    x0,y0 = int(gx*w),int(gy*h)
    n = int(13*scale)
    roi = frame[max(0,y0-n):y0+n,max(0,x0-n):x0+n]
    mask = np.maximum(roi.min(2).astype('f')-196,0)
    m = cv.moments(mask)
    power = min(1,m['m00']/(2270*scale**2))
    center = previous[0]
    if power>.01:
        target = np.array([max(0,x0-n)+m['m10']/m['m00'],max(0,y0-n)+m['m01']/m['m00']])
        center = .65*center+.35*target
    power = power if previous[1] is None else .72*previous[1]+.28*power
    previous[:] = center,power
    return center,power


def worker_count():
    cores = len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count() or 1
    try:
        quota,period = Path('/sys/fs/cgroup/cpu.max').read_text().split()
        cores = min(cores,int(quota)//int(period))
    except (OSError,ValueError):
        pass
    return max(1,min(4,cores))


def ordered_frames(jobs, process, workers):
    # Bound resident frames even when a slow task delays output.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for job in jobs:
            pending.append(pool.submit(process,*job))
            if len(pending)>=workers+1:
                yield pending.popleft().result()
        for future in pending:
            yield future.result()


def render(frame, t, args, glint, reflection=None):
    h,w = frame.shape[:2]
    scale = w/960
    layer = np.empty(frame.shape,np.float32)
    # Warm backlight travels towards the edge as the flower opens.
    pos = np.array([args.x*w,args.y*h])+scale*np.array([-120*t, -39*t])
    axis = np.array([w/2,h/2])-pos
    energy = (.34+.66*np.cos(t*2.5-.56)**2)*args.light
    # Low resolution diffusion and a broad, asymmetric veil.
    y,x = np.mgrid[:h:4,:w:4].astype('f')
    u,v = (x-pos[0])/scale,(y-pos[1])/scale
    r = np.hypot(u,v)
    veil = .26*np.exp(-r/187)+.8*np.exp(-r/54)
    layer[:] = cv.resize(veil,(w,h))[:,:,None]*sun*energy
    illuminate(layer,pos,solar,white*energy*12500)
    spot(layer,pos,49,white*energy*2,'glow')
    if reflection is not None:
        # Relative to the same primary flux, with an explicit SDR art gain.
        layer += reflection*(white*energy*12500*args.ghost_gain*scale**2)
    else:
        for z,size,tint in ghosts:
            for k in range(3):
                spot(layer,pos+axis*(z+.006*(k-1)),size*(1+.027*(k-1)),
                     channels[k]*tint[k]*energy)
    for px,py,rad,gain in motes:
        center = (px*w+scale*rad*.8*t,py*h-scale*rad*1.3*t)
        spot(layer,center,rad,sun*gain*energy)
    center,power = glint
    if power>.001:
        illuminate(layer,center,star,white*power*560)
        spot(layer,center,61,white*power*.37,'glow')
    # Compress added highlights while keeping unlit pixels unchanged.
    base = cv.LUT(cv.cvtColor(frame,cv.COLOR_BGR2RGB),lut)
    room = np.maximum(1-base,.0001)
    layer /= room
    np.negative(layer,out=layer)
    np.exp(layer,out=layer)
    layer *= -1
    layer += 1
    layer *= room
    result = base+layer
    return cv.cvtColor(encode[np.clip(result*65535,0,65535).astype('uint16')],cv.COLOR_RGB2BGR)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source')
    parser.add_argument('output')
    parser.add_argument('--light',type=float,default=1)
    parser.add_argument('--x',type=float,default=.095)
    parser.add_argument('--y',type=float,default=.02)
    parser.add_argument('--glint',type=float,nargs=2,default=(.313,.637))
    parser.add_argument('--blades',type=int,default=7)
    parser.add_argument('--fstop',type=float,default=11)
    parser.add_argument('--pitch',type=float,default=4,help='effective pixel pitch in micrometers')
    parser.add_argument('--rotation',type=float,default=12)
    parser.add_argument('--ghost-cache',type=Path)
    parser.add_argument('--ghost-interpolation',choices=('linear','cubic'),default='linear')
    parser.add_argument('--ghost-stride',type=int)
    parser.add_argument('--ghost-gain',type=float,default=1.)
    parser.add_argument('--workers',type=int,default=worker_count())
    parser.add_argument('--encoder',choices=('cpu','nvenc'),default='cpu')
    args=parser.parse_args()
    codec=['-c:v','libx264','-crf','14']
    if args.encoder=='nvenc':
        codec=['-c:v','h264_nvenc','-preset','p6','-rc','vbr','-cq','14','-b:v','0']
        probe=subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=s=320x240',
                              '-frames:v','1',*codec,'-f','null','-'],capture_output=True)
        if probe.returncode:
            parser.error('NVENC unavailable. Use --encoder cpu. '+probe.stderr.decode(errors='replace'))

    if args.ghost_gain<0 or not np.isfinite(args.ghost_gain):
        parser.error('Invalid ghost gain')
    if args.ghost_stride is not None and args.ghost_stride<1:
        parser.error('Stride must be positive')
    if (args.ghost_stride or args.ghost_interpolation!='linear') and not args.ghost_cache:
        parser.error('Interpolation requires --ghost-cache')
    if args.ghost_gain!=1 and not args.ghost_cache:
        parser.error('--ghost-gain requires --ghost-cache')
    if args.workers<1:
        parser.error('workers must be positive')
    cv.setNumThreads(1)
    start=perf_counter()
    if not (3<=args.blades<=22 and args.pitch>0 and .5<=args.fstop/args.pitch<=16 and np.isfinite(args.rotation)):
        parser.error('Use 3–22 blades, finite rotation and fstop/pitch between 0.5 and 16')
    if not all(0<=k<=1 for k in args.glint) or args.light<0:
        parser.error('Glint must be inside the frame and light must be nonnegative')
    cap=cv.VideoCapture(args.source)
    total=int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    if total<2:
        parser.error('Expected a multi-frame CFR video')
    w,h=[int(cap.get(k)) for k in (3,4)]
    fps=Fraction(cap.get(cv.CAP_PROP_FPS)).limit_denominator(1001)
    cache=None
    if args.ghost_cache:
        from ghost_cache import GhostCache
        geometry=dict(width=w,height=h,frames=total,blades=args.blades,fstop=args.fstop,
                      rotation=args.rotation,x=args.x,y=args.y)
        cache=GhostCache(args.ghost_cache,geometry,args.ghost_stride,method=args.ghost_interpolation)
        print(f'Loaded {len(cache.keys)} ghost keys for {total} frames')
    previous=[np.array(args.glint)*[w,h],None]
    lut=np.linspace(0,1,256,dtype='f')
    lut=np.where(lut<=.04045,lut/12.92,((lut+.055)/1.055)**2.4)
    ramp=np.linspace(0,1,65536)
    encode=np.rint(255*np.where(ramp<=.0031308,12.92*ramp,1.055*ramp**(1/2.4)-.055)).astype('uint8')
    star=diffraction(args.blades,args.fstop,args.pitch,args.rotation)
    # Approximate the extended source separately from a point reflection.
    solar=cv.GaussianBlur(star,(0,0),1.35*w/960)
    channels=np.eye(3,dtype='f')
    ghosts=[(.47,29,(.061,.017,.004)),(.68,8,(.02,.06,.027)),
            (1.32,17,(.013,.044,.036)),(1.57,44,(.014,.038,.065)),
            (1.87,83,(.063,.016,.009)),(1.97,33,(.04,.017,.007))]
    motes=[(rng.random(),rng.random(),rng.uniform(3,32),rng.uniform(.007,.077)) for _ in range(23)]
    def jobs():
        for i in range(total):
            ok,frame=cap.read()
            if not ok:
                raise RuntimeError(f'Decode failed at frame {i}')
            yield frame,i/(total-1),args,track_glint(frame,args,previous),cache.at(i) if cache else None

    with subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24',
          '-s',f'{w}x{h}','-r',str(fps),'-i','-',*codec,
          '-pix_fmt','yuv420p','-movflags','+faststart',args.output],stdin=subprocess.PIPE) as proc:
        for image in ordered_frames(jobs(),render,args.workers):
            proc.stdin.write(image)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('Encoding failed')
    elapsed=perf_counter()-start
    print(f'{args.workers} workers, {total} frames, {elapsed:.3f}s, {total/elapsed:.2f} fps')
