"""Geometric ray displacements for the 35 mm rack-focus experiment."""
from dataclasses import dataclass
import numpy as np

from rack_focus import NEAR, FAR, PITCH, radius


def pupil(count, blades=0, rotation=0.):
    """Equal-area spiral on a disk, clipped by the actual straight blade edges."""
    if not isinstance(count,int) or not 16<=count<=1048576:
        raise ValueError('Expected 16 to 1048576 pupil samples')
    if blades not in (0,*range(3,33)) or not np.isfinite(rotation):
        raise ValueError('Invalid aperture')
    i=np.arange(count)
    rho=np.sqrt((i+.5)/count)
    angle=i*(np.pi*(3-np.sqrt(5)))
    if blades:
        sector=2*np.pi/blades
        folded=(angle-np.deg2rad(rotation)+sector/2)%sector-sector/2
        keep=rho*np.cos(folded)<=np.cos(sector/2)
        rho,angle=rho[keep],angle[keep]
    return np.column_stack((rho*np.cos(angle),rho*np.sin(angle)))


@dataclass(frozen=True)
class Prescription:
    # Longitudinal ray intercept difference in micrometres at f/1.
    spherical: float=0.
    # Residual green-to-red focal separation of an illustrative achromat (um).
    axial: float=0.
    ripple: float=0.  # optical path amplitude at the exit pupil, micrometres
    rings: float=7.   # cycles across the radius of the f/1 pupil

    def __post_init__(self):
        if not abs(self.spherical)<=1600:
            raise ValueError('Expected spherical aberration within 1600 micrometres')

        if not abs(self.axial)<=600:
            raise ValueError('Expected axial colour within 600 micrometres')

        if not (abs(self.ripple)<=.8 and 1<=self.rings<=16):
            raise ValueError('Expected |ripple| <= 0.8 micrometres and 1..16 rings')

    def error(self,points,fstop,channel=1):
        """Signed radial offset per unit pupil coordinate, in sensor pixels."""
        if not 1<=fstop<=32:
            raise ValueError('Expected f/1 to f/32')
        rho2=np.sum(points**2,axis=1)
        # Primary longitudinal spherical aberration grows quadratically with
        # aperture radius. Balance at the minimum RMS spot for the full disk.
        shift=self.spherical*(rho2-2/3)/fstop**2
        if channel not in (0,1,2):
            raise ValueError('Expected RGB channel 0, 1 or 2')
        # Red and blue have nearly coincident foci, leaving secondary colour.
        shift=shift+self.axial*(-.5,.5,-.35)[channel]
        error=shift/(2*fstop*PITCH*1e6)
        if self.ripple:
            # OPD = A cos(k rho / N). Convert its slope to transverse error.
            # sin(k rho / N) / rho has a finite on-axis limit.
            k=2*np.pi*self.rings
            error-=2*self.ripple*k*k*np.sinc(2*self.rings*np.sqrt(rho2)/fstop)/(fstop*PITCH*1e6)
        return error

    def rays(self,points,focus,fstop=1.2,channel=1):
        if not NEAR<=focus<=FAR:
            raise ValueError('Focus outside the two reference planes')
        error=self.error(points,fstop,channel)
        return tuple(points*(radius(z,focus,fstop)+error)[:,None] for z in (FAR,NEAR))
