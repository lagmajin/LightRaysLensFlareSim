"""Lens-fixed diffraction styles and camera-relative triplet reflections."""
import cv2 as cv
import numpy as np

from daylight import diffraction
from starburst import soften_boundary

# Blade count, edge curvature.
STYLES={'custom':None,'cross':(4,.015),'six':(6,.055),
        'fine':(9,.06),'scope':(8,.26)}


def aperture(style,blades,rotation):
    if style not in STYLES:
        raise ValueError('Unknown aperture style')
    if STYLES[style]:
        blades,curve=STYLES[style]
    else:
        curve=.10
    psf=soften_boundary(diffraction(blades,16,5.2,rotation,curvature=curve,tolerance=.85))
    return blades,rotation,finish_aperture(style,psf)


def finish_aperture(style,psf):
    kernel=.95*cv.GaussianBlur(psf,(0,0),.95)+.05*cv.GaussianBlur(psf,(0,0),19)
    if style=='scope':
        # Stylized cylindrical streak. Keep the streak parallel to sensor rows.
        y,x=np.ogrid[-320:321,-320:321]
        stripe=np.exp(-abs(x)/85)*(1-(x/320)**2)**2
        stripe=stripe*(np.exp(-.5*(y/1.25)**2)+.06*np.exp(-.5*(y/6)**2))
        out=(stripe[:,:,None]*np.array([.05,.32,1.])*.00017).astype('f')
        out[192:449,192:449]+=.35*kernel
        kernel=out
    return kernel


def reflection_field(shape,tracks,blades,rotation,ghost,veil):
    """Trace the compact paths on a 320-wide field and feather weak sources."""
    h,w=shape
    width=320
    height=max(1,round(h*width/w))
    layer=np.zeros((height,width,3),'f')
    y,x=np.ogrid[:height,:width]
    for t in tracks:
        power=t.power*(720/h)**1.64
        fade=np.clip((power-4)/12,0,1)
        strength=fade*fade*(3-2*fade)*power/40*min(1,t.age/4)**2
        if not strength:
            continue
        pos=(t.pos+.5)*[width/w,height/h]-.5
        if ghost:
            from bundle_trace import layer as trace
            # Four distinct reflecting surfaces, two return paths.
            field=trace((height,width),pos,count=49152,bands=7,fstop=16.,
                        blades=blades,rotation=rotation,film_nm=119.,
                        pairs=((0,2),(3,5)))
            field=cv.GaussianBlur(field,(0,0),1.55,borderType=cv.BORDER_CONSTANT)
            layer+=field*(strength*ghost*3e5)*t.tint
        if veil:
            r2=((x-pos[0])**2+(y-pos[1])**2)/width**2
            glow=.018/(1+55*r2)+.005/(1+4*r2)
            layer+=glow[:,:,None]*(strength*veil)*t.tint
    return cv.resize(layer,(w,h),interpolation=cv.INTER_LINEAR)


def extended_source(kernel,spread):
    """Approximate the emitting core with a separable Gaussian in sensor axes."""
    # Saturated SDR footprints include bloom. Retain only part of their width.
    sx,sy=np.clip(.26*np.asarray(spread),.25,6.)
    return cv.GaussianBlur(kernel,(0,0),sigmaX=sx,sigmaY=sy,borderType=cv.BORDER_CONSTANT)


class VideoField:
    """Precompute PSFs for measured SDR lights, without applying vignetting twice."""
    def __init__(self,style,blades,rotation,n):
        from field_optics import Wavefront
        if n not in (3,5,9):
            raise ValueError('Expected a 3, 5 or 9 point field axis')
        curve=STYLES[style][1] if STYLES[style] else .10
        self.wave=Wavefront(blades,rotation,16,0.,curve)
        self.style=style
        self.n=n
        self.shape=None

    def response(self,u,v,bands):
        return finish_aperture(self.style,self.wave.diffraction(u,v,bands)[0])

    def lookup(self,shape,pos):
        from field_optics import interpolate,grid
        h,w=shape
        if self.shape!=shape:
            f=max(h,w)/(2*np.tan(np.deg2rad(42)))
            self.table=grid(self,shape,f,pad=0,n=self.n)
            self.shape=shape
        x,y=pos
        return interpolate(self.table,x/max(w-1,1),y/max(h-1,1))
