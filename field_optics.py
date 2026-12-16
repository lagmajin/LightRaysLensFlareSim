"""Field-dependent monochromatic wavefronts for night_hdr."""
import cv2 as cv
import numpy as np

from daylight import blade_pupil, detector_spectrum
from starburst import soften_boundary
from sunlight import halo


def complex_intensity(amplitude,opd_nm,nm,size=2048):
    """PSF of a complex pupil. OPD is an optical path difference in nm."""
    phase=opd_nm*(2*np.pi/nm)
    pupil=np.zeros((size,size,2),'f')
    h,w=amplitude.shape
    pupil[:h,:w,0]=amplitude*np.cos(phase)
    pupil[:h,:w,1]=amplitude*np.sin(phase)
    real,imag=cv.split(cv.dft(pupil,nonzeroRows=h))
    return np.fft.fftshift(real*real+imag*imag)


class Wavefront:
    def __init__(self,blades,rotation,fstop,scatter,curvature=.09):
        self.pupil=blade_pupil(blades,rotation,curvature,.85)
        self.fstop=fstop
        self.scatter=scatter
        self.halo=soften_boundary(halo(128,8))
        self.y,self.x=(np.mgrid[:320,:320].astype('f')-159.5)/128
        self.r2=self.x**2+self.y**2

    def diffraction(self,u,v,bands=9):
        # Sensor slopes. The image is inverted in the optical train.
        # Pupil vignetting from a circular barrel ahead of the aperture.
        mask=np.clip(154.-128*np.hypot(self.x-.52*u,self.y-.52*v),0,1)
        amp=self.pupil*mask
        throughput=float(np.sum(amp*amp)/np.sum(self.pupil*self.pupil))
        # Third-order coma and astigmatism, fixed example coefficients in nm.
        along=u*self.x+v*self.y
        across=v*self.x-u*self.y
        opd=85*(3*self.r2-2)*along+42*(along**2-across**2)
        spectra=((nm,complex_intensity(amp,opd,float(nm)))
                 for nm in np.linspace(400,720,bands))
        psf=soften_boundary(detector_spectrum(spectra,self.fstop,5.2,2048,256))
        return psf,throughput

    def response(self,u,v,bands=9):
        psf,throughput=self.diffraction(u,v,bands)
        out=(1-self.scatter)*psf+self.scatter*self.halo
        return cv.GaussianBlur(out,(0,0),1.15)*throughput


def grid(wave,shape,focal,pad=128,n=5,bands=9):
    """Sample slopes at the corners and interior of the padded sensor."""
    h,w=shape
    x=np.linspace(-(w-1)/2-pad,(w-1)/2+pad,n)/focal
    y=np.linspace(-(h-1)/2-pad,(h-1)/2+pad,n)/focal
    return np.array([[wave.response(float(u),float(v),bands) for u in x] for v in y])


def interpolate(table,x,y):
    """Bilinear interpolation, x and y normalized to the padded raster."""
    n=len(table)-1
    u,v=np.clip([x,y],0,1)*n
    i,j=min(int(u),n-1),min(int(v),n-1)
    a,b=float(u-i),float(v-j)
    return ((1-b)*((1-a)*table[j,i]+a*table[j,i+1])+
            b*((1-a)*table[j+1,i]+a*table[j+1,i+1]))
