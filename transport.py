"""Local camera transport and low-rank convolution for real intensity PSFs."""
import cv2 as cv
import numpy as np


class RayBundle:
    """Second-order angular transport about a reference pitch, exact yaw shift."""

    def __init__(self,u,v,pitch):
        self.pitch=pitch
        forward=np.cos(pitch)-v*np.sin(pitch)
        up=np.sin(pitch)+v*np.cos(pitch)
        d2=u*u+forward*forward
        d=np.sqrt(d2)
        if np.min(d)<.1:
            raise ValueError('Projection too close to a pole')
        self.lon=np.arctan2(u,forward)
        self.lat=np.arctan2(up,d)
        self.dx=u*up/d2
        self.dy=forward/d
        self.xx=.5*u*forward*(d2+2*up*up)/(d2*d2)
        self.yy=-.5*up*u*u/(d*d2)

    def angles(self,yaw,pitch):
        t=pitch-self.pitch
        return self.lon-yaw+t*(self.dx+t*self.xx),self.lat+t*(self.dy+t*self.yy)


class SeparablePSF:
    """Experimental truncated SVD for a dense RGB emitter field."""

    def __init__(self,kernel,rank):
        if not 1<=rank<=min(kernel.shape[:2]):
            raise ValueError('Invalid PSF rank')
        self.filters=[]
        for plane in cv.split(kernel):
            u,s,v=np.linalg.svd(plane,full_matrices=False)
            a=(u[:,:rank]*s[:rank]).T.copy()
            b=v[:rank].copy()
            energy=a.sum(1)@b.sum(1)
            if energy<=0:
                raise ValueError('PSF must have positive integral')
            a*=plane.sum()/energy
            self.filters.append(list(zip(a,b)))

    def apply(self,image):
        channels=[]
        for src,filters in zip(cv.split(image),self.filters):
            dst=np.zeros_like(src,dtype='f')
            for vertical,horizontal in filters:
                dst+=cv.sepFilter2D(src,cv.CV_32F,horizontal[::-1],vertical[::-1],
                                    borderType=cv.BORDER_CONSTANT)
            channels.append(dst)
        # Keep signed residuals visible to the error measurement.
        return cv.merge(channels)
