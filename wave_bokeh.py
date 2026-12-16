"""Axisymmetric scalar diffraction check for the rack-focus lens.

Only the validation script needs SciPy. All radii passed to the public comparison
functions are in sensor pixels. Optical path differences are in micrometres.
"""
import numpy as np

from rack_focus import PITCH


def optical_path(rho,defocus,lens,fstop,channel):
    """Radial OPD whose slope gives the geometric ray displacement."""
    q=rho*rho
    path=(PITCH*1e6)*defocus*q/(4*fstop)
    path+=lens.spherical*(q*q/4-q/3)/(4*fstop**4)
    path+=lens.axial*(-.5,.5,-.35)[channel]*q/(8*fstop**2)
    path+=lens.ripple*np.cos(2*np.pi*lens.rings*rho/fstop)
    return path


def diffraction(rho,transmission,x):
    """Radial Fraunhofer intensity as power per unit x, x = r*pitch/(lambda*N).

    Use real GEMM for both quadratures. Share a Bessel matrix across defocus
    values and bound memory even when the sensor grid greatly oversamples.
    """
    from scipy.special import j0
    n=transmission.shape[1]
    pupil=(rho/len(rho))[:,None]*transmission
    parts=np.column_stack((pupil.real,pupil.imag))
    for lo in range(0,len(x),512):
        pos=x[lo:lo+512,None]
        mat=j0(np.pi*pos*rho[None,:])
        field=mat@parts
        power=2*np.pi**2*pos*(field[:,:n]**2+field[:,n:]**2)
        yield lo,power


def spread(radial,edges,sigma):
    """Integrate a 2D Gaussian over azimuth at each strictly positive annulus centre."""
    from scipy.special import i0e
    r=(edges[:-1]+edges[1:])*.5
    u=r[:,None]*radial[None,:]/sigma**2
    density=r[:,None]/sigma**2*i0e(u)*np.exp(-.5*((r[:,None]-radial[None,:])/sigma)**2)
    return density*np.diff(edges)[:,None]


def histogram(pos,weights,count,step):
    """Linearly deposit radial probability mass in bins starting at zero."""
    z=pos/step
    index=np.floor(z).astype(int)
    if np.any(index<0) or np.any(index>=count-1):
        raise ValueError('Radius outside detector grid')
    frac=(z-index)[:,None]
    out=np.zeros((count,weights.shape[1]))
    np.add.at(out,index,weights*(1-frac))
    np.add.at(out,index+1,weights*frac)
    return out


def compare(defocus,lens,channel=1,wavelength=.55,fstop=1.2,samples=4096,
            steps=6,extent=52.,sigma=.72):
    """Return wave and ray annular energies after a shared sensor blur, and raw energy."""
    if (samples<16 or steps<2 or not 1<=fstop<=32 or wavelength<=0 or
            sigma<=0 or extent<=0 or np.ndim(defocus)!=1 or not len(defocus)):
        raise ValueError('Invalid quadrature or optical settings')
    pitch=PITCH*1e6
    pixel_scale=wavelength*fstop/pitch
    rho=(np.arange(samples)+.5)/samples
    phases=np.array([optical_path(rho,v,lens,fstop,channel) for v in defocus]).T
    amplitudes=np.exp((2j*np.pi/wavelength)*phases)
    # Simpson weights in detector space. The area element vanishes at x=0.
    intervals=2*int(np.ceil(extent/pixel_scale*steps/2))
    x=np.arange(intervals+1)/steps
    measure=np.ones(len(x))
    measure[1:-1:2]=4
    measure[2:-1:2]=2
    measure/=3*steps
    step=1/32
    grid=np.arange(0,max(extent,x[-1]*pixel_scale)+2*step,step)
    wave=np.zeros((len(grid),len(defocus)))
    for lo,power in diffraction(rho,amplitudes,x):
        sl=slice(lo,lo+len(power))
        wave+=histogram(x[sl]*pixel_scale,power*measure[sl,None],len(grid),step)
    total=wave.sum(0)
    wave/=total
    points=np.column_stack((rho,np.zeros_like(rho)))
    offset=lens.error(points,fstop,channel)
    geom=np.column_stack([histogram(np.abs((d+offset)*rho),(2*rho/samples)[:,None],
                                    len(grid),step) for d in defocus])
    edges=np.arange(0,extent+5*sigma+.125,.125)
    sensor=spread(grid,edges,sigma)
    return sensor@wave,sensor@geom,total
