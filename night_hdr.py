"""Lens diffraction from a moving perspective view of a linear RGB panorama."""
import argparse
import subprocess
from contextlib import ExitStack
from pathlib import Path

import cv2 as cv
import numpy as np

from daylight import diffraction
from starburst import soften_boundary
from sunlight import deposit, halo


class Panorama:
    def __init__(self, rgb, shape=(540,960), fov=84., floor=3.):
        if rgb.ndim!=3 or not np.issubdtype(rgb.dtype,np.floating):
            raise ValueError('Expected floating-point RGB data')
        rows,cols=rgb.shape[:2]
        h,w=shape
        if (rgb.shape!=(rows,rows*2,3) or not np.isfinite(rgb).all()
                or min(h,w,rows)<1 or rgb.min()<0 or not 0<fov<160 or not 0<floor<np.inf):
            raise ValueError('Expected a nonnegative linear 2:1 panorama, valid FOV and floor')
        self.shape=shape
        self.f=w/(2*np.tan(np.deg2rad(fov/2)))
        self.scale=rows/np.pi
        peak=rgb.max(2)
        y,x=np.where(peak>floor)
        self.base=rgb.astype(np.float32,copy=True)
        self.base[y,x]*=(floor/peak[y,x])[:,None]
        lat=(.5-(y+.5)/rows)*np.pi
        self.lon=(x+.5)/self.scale
        self.sin,self.cos=np.sin(lat),np.cos(lat)
        omega=2*np.sin(.5/self.scale)*self.cos/self.scale
        self.flux=(rgb[y,x]-self.base[y,x])*(omega*self.f**2)[:,None]
        self.u=((np.arange(w,dtype='f')+.5-w/2)/self.f)[None,:]
        self.v=((h/2-np.arange(h,dtype='f')-.5)/self.f)[:,None]
        self.vignette=(1+self.u**2+self.v**2)**-2

    def background(self,yaw,pitch):
        z=np.cos(pitch)-self.v*np.sin(pitch)
        y=self.v*np.cos(pitch)+np.sin(pitch)
        lon=(yaw%(2*np.pi))+np.arctan2(self.u,z)
        lat=np.arctan2(y,np.hypot(self.u,z))
        xmap=(lon*self.scale-.5).astype('f')
        ymap=np.clip(self.scale*(np.pi/2-lat)-.5,0,self.base.shape[0]-1).astype('f')
        return cv.remap(self.base,xmap,ymap,cv.INTER_LINEAR,borderMode=cv.BORDER_WRAP)*self.vignette[:,:,None]

    def lights(self,yaw,pitch,pad):
        h,w=self.shape
        z=self.cos*np.cos(self.lon-yaw)
        d=self.sin*np.sin(pitch)+z*np.cos(pitch)
        keep=d>1e-6
        x=self.f*(self.cos*np.sin(self.lon-yaw))[keep]/d[keep]
        y=self.f*(z*np.sin(pitch)-self.sin*np.cos(pitch))[keep]/d[keep]
        # Perspective Jacobian d^-3 times natural vignetting d^4.
        return deposit((h+2*pad,w+2*pad),x+(w-1)/2+pad,y+(h-1)/2+pad,
                       self.flux[keep]*d[keep,None])


class Lens:
    """Cache real DFTs. The padding protects the retained crop from circular wrap."""
    def __init__(self,shape,kernel,dtype=np.float64):
        h,w=shape
        self.pad=r=len(kernel)//2
        if not r or kernel.shape!=(2*r+1,2*r+1,3):
            raise ValueError('Expected an odd square RGB kernel')
        self.input_shape=(h+2*r,w+2*r,3)
        self.size=(cv.getOptimalDFTSize(h+2*r),cv.getOptimalDFTSize(w+2*r))
        self.transfer=[]
        for plane in cv.split(kernel):
            a=np.zeros(self.size,dtype)
            a[:2*r+1,:2*r+1]=plane
            self.transfer.append(cv.dft(np.roll(a,(-r,-r),(0,1))))

    def apply(self,light):
        if light.shape!=self.input_shape:
            raise ValueError('Expected a padded sensor image')
        r=self.pad
        h,w=light.shape[:2]
        out=[]
        for src,tf in zip(cv.split(light),self.transfer):
            a=cv.copyMakeBorder(src.astype(tf.dtype,copy=False),0,self.size[0]-h,0,self.size[1]-w,cv.BORDER_CONSTANT)
            product=cv.mulSpectrums(cv.dft(a),tf,0)
            result=cv.idft(product,flags=cv.DFT_SCALE)
            out.append(np.maximum(result[r:h-r,r:w-r],0))
        return cv.merge(out)



class FieldLens:
    """Bilinearly interpolate the pupil at each light, using overlap-add."""
    def __init__(self,shape,table):
        h,w=shape
        n=len(table)
        self.pad=r=table.shape[2]//2
        self.nodes=[]
        self.gain=np.zeros((h,w),'f')

        def support(length,index):
            axis=np.linspace(0,n-1,length+2*r,dtype='f')
            weight=np.maximum(1-np.abs(axis-index),0)
            indices=np.flatnonzero(weight)
            a,b=int(indices[0]),int(indices[-1])+1
            # Full convolution begins at a-2r in the retained sensor.
            lo=max(0,a-2*r)
            hi=min(length,b)
            return (slice(a,b),slice(lo,hi),slice(lo+2*r-a,hi+2*r-a),
                    weight[a:b],weight[r:-r])

        for j,row in enumerate(table):
            sy,y,cy,wy,gy=support(h,j)
            for i,kernel in enumerate(row):
                sx,x,cx,wx,gx=support(w,i)
                throughput=kernel.sum((0,1),dtype='d').mean()
                self.gain+=throughput*gy[:,None]*gx
                size=(cv.getOptimalDFTSize(len(wy)+2*r),cv.getOptimalDFTSize(len(wx)+2*r))
                spectra=[]
                for band in cv.split(kernel):
                    a=np.zeros(size,'d')
                    a[:2*r+1,:2*r+1]=band
                    spectra.append(cv.dft(a,nonzeroRows=len(kernel)))
                self.nodes.append(((sy,sx),(y,x),(cy,cx),wy[:,None]*wx,spectra))

    def apply(self,light):
        out=np.zeros((*self.gain.shape,3),'d')
        for source,target,crop,weights,spectra in self.nodes:
            tile=light[source]
            if not np.any(tile):
                continue
            h,w=weights.shape
            a=np.zeros_like(spectra[0])
            for c,(src,tf) in enumerate(zip(cv.split(tile),spectra)):
                a[:h,:w]=src*weights
                product=cv.mulSpectrums(cv.dft(a,nonzeroRows=h),tf,0)
                result=cv.idft(product,flags=cv.DFT_SCALE)
                out[target][:,:,c]+=result[crop]
        return np.maximum(out,0)


def optics(blades=8,rotation=8.,fstop=11.,scatter=.012):
    psf=soften_boundary(diffraction(blades,fstop,5.2,rotation,curvature=.09,tolerance=.85))
    kernel=(1-scatter)*psf+scatter*soften_boundary(halo(128,8))
    return cv.GaussianBlur(kernel,(0,0),1.15)


def develop(rgb,exposure):
    x=rgb*exposure
    return np.uint8(255*(x/(1+x))**(1/2.2)+.5)[:,:,::-1].copy()


# Central longitude and latitude in degrees, followed by exposure in linear light.
SHOTS={
    'cobblestone_street_night':(175.,9.,.48),
    'vignaioli_night':(161.,4.,.22),
    'zwinger_night':(202.,6.,.45),
    'modern_buildings_night':(51.,2.,.105),
}


def pose(center,t,arc):
    yaw,pitch=center
    return np.deg2rad([yaw+arc*(t-.5),pitch+.75*np.sin(t*np.pi)])


def shutter(panorama,r,poses):
    if not len(poses):
        raise ValueError('A shutter needs at least one sample')
    bg=np.zeros((*panorama.shape,3),'f')
    h,w=panorama.shape
    lights=np.zeros((h+2*r,w+2*r,3),'f')
    for yaw,pitch in poses:
        bg+=panorama.background(yaw,pitch)
        lights+=panorama.lights(yaw,pitch,r)
    return bg,lights


def integrate(panorama,lens,poses):
    """Only one convolution is required for a static sensor-space kernel."""
    bg,lights=shutter(panorama,lens.pad,poses)
    if isinstance(lens,FieldLens):
        bg*=lens.gain[:,:,None]
    return (bg+lens.apply(lights))/len(poses)


def radial_average(kernel):
    """Keep total energy in each one-pixel annulus, independently per band."""
    r=len(kernel)//2
    y,x=np.ogrid[-r:r+1,-r:r+1]
    bins=np.rint(np.hypot(x,y)).astype(int).ravel()
    counts=np.bincount(bins)
    result=np.empty_like(kernel)
    for c,band in enumerate(cv.split(kernel)):
        means=np.bincount(bins,weights=band.ravel())/np.maximum(counts,1)
        result[:,:,c]=means[bins].reshape(band.shape)
    return result


def frames(pano,center,exposure,kernel,arc=24.,samples=4,count=150,compare=False):
    if count<1 or samples<1:
        raise ValueError('Expected positive frame and sample counts')
    if kernel.ndim==5:
        lens=FieldLens(pano.shape,kernel)
        if compare:
            control=FieldLens(pano.shape,np.array([[radial_average(k) for k in row]
                                                   for row in kernel]))
    else:
        lens=Lens(pano.shape,kernel)
        if compare:
            control=Lens(pano.shape,radial_average(kernel))
    offsets=((np.arange(samples)+.5)/samples-.5)*.5
    for i in range(count):
        poses=[pose(center,(i+offset)/max(count-1,1),arc) for offset in offsets]
        bg,lights=shutter(pano,lens.pad,poses)
        if isinstance(lens,FieldLens):
            bg*=lens.gain[:,:,None]
        result=develop(bg+lens.apply(lights),exposure/samples)
        reference=None
        if compare:
            reference=develop(bg+control.apply(lights),exposure/samples)
        yield result,reference


def render(args):
    cv.setNumThreads(1)
    rgb=cv.imread(str(args.source),cv.IMREAD_UNCHANGED)
    if rgb is None or rgb.ndim!=3:
        raise ValueError('Cannot decode RGB panorama')
    pano=Panorama(rgb[:,:,::-1])
    defaults=SHOTS.get(args.source.stem.removesuffix("_2k"),(180.,0.,1.))
    yaw,pitch,exposure=[v if v is not None else d for v,d in
                        zip((args.yaw,args.pitch,args.exposure),defaults)]
    if args.field:
        from field_optics import Wavefront, grid
        wave=Wavefront(args.blades,args.rotation,args.fstop,args.scatter)
        kernel=grid(wave,pano.shape,pano.f,n=args.field)
    else:
        kernel=optics(args.blades,args.rotation,args.fstop,args.scatter)
    h,w=pano.shape
    with ExitStack() as stack:
        def writer(path,width):
            cmd=['ffmpeg','-loglevel','error','-n','-f','rawvideo','-pixel_format',
                 'bgr24','-video_size',f'{width}x{h}','-framerate','30','-i','-',
                 '-c:v','libx264','-threads','2','-crf','13','-pix_fmt','yuv420p',
                 '-movflags','+faststart',str(path)]
            return stack.enter_context(subprocess.Popen(cmd,stdin=subprocess.PIPE))
        main=writer(args.output,w)
        side=writer(args.compare,2*w) if args.compare else None
        for result,control in frames(pano,(yaw,pitch),exposure,kernel,args.arc,
                                     args.samples,compare=bool(side)):
            main.stdin.write(result)
            if side:
                side.stdin.write(np.hstack((control,result)))
    if main.returncode or (side and side.returncode):
        raise RuntimeError('Encoding failed')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--compare',type=Path)
    parser.add_argument('--yaw',type=float)
    parser.add_argument('--pitch',type=float)
    parser.add_argument('--exposure',type=float)
    parser.add_argument('--blades',type=int,default=8)
    parser.add_argument('--rotation',type=float,default=8.)
    parser.add_argument('--fstop',type=float,default=11.)
    parser.add_argument('--scatter',type=float,default=.012)
    parser.add_argument('--samples',type=int,default=4)
    parser.add_argument('--field',type=int,choices=(3,5,9))
    parser.add_argument('--arc',type=float,default=24.)
    args=parser.parse_args()
    if (not 1<=args.samples<=128 or not 4<=args.blades<=32 or not 5.6<=args.fstop<=32
            or not 0<=args.scatter<=1 or not np.isfinite([args.rotation,args.arc]).all()
            or (args.exposure is not None and not 0<args.exposure<np.inf)
            or (args.yaw is not None and not np.isfinite(args.yaw))
            or (args.pitch is not None and not -90<=args.pitch<=90)):
        parser.error('Invalid camera parameters')
    render(args)
