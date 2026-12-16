"""Double reflection ghosts for an illustrative air-spaced triplet.

Distances in mm. Scene at -z, sensor at +z. Input coordinates follow the
displayed image (the inversion of a camera image is already accounted for).
"""
from itertools import combinations
from functools import lru_cache

import cv2 as cv
import numpy as np

# vertex z, signed radius, clear radius, glass after surface (Cauchy A,B)
# Zero radius is a diaphragm, never a reflecting surface.
AIR = (1., 0.)
CROWN = (1.5046, .0042)
FLINT = (1.598, .0085)
SURFACES = (
    (0.,   38., 14., CROWN),
    (5.,  -90., 14., AIR),
    (10., -48., 11., FLINT),
    (12.,  48., 11., AIR),
    (15.,   0., 10., AIR),
    (19.,  60., 13., CROWN),
    (24., -30., 13., AIR),
)
PAIRS = tuple(combinations([i for i,s in enumerate(SURFACES) if s[1]], 2))


def indices(nm):
    return (1.,) + tuple(a+b/(nm*.001)**2 for _,_,_,(a,b) in SURFACES)


def paraxial():
    """Trace one unit-height parallel ray with reduced slope n*theta."""
    n = indices(550)
    y, u, last = 1., 0., 0.
    for i,(z,r,_,_) in enumerate(SURFACES):
        y += (z-last)*u/n[i]
        if r:
            u -= (n[i+1]-n[i])*y/r
        else:
            pupil_scale = y
        last = z
    return -1/u, last-y/u, pupil_scale


FOCAL, SENSOR, STOP_SCALE = paraxial()


def itinerary(pair):
    if pair is None:
        return range(len(SURFACES))
    a,b = pair
    return (*range(b+1), *range(b-1,a-1,-1), *range(a+1,len(SURFACES)))


def fresnel(cos_i, cos_t, ni, nt):
    s = (ni*cos_i-nt*cos_t)/(ni*cos_i+nt*cos_t)
    p = (nt*cos_i-ni*cos_t)/(nt*cos_i+ni*cos_t)
    return (s*s+p*p)*.5


@lru_cache(maxsize=8)
def samples(count):
    # Same low-discrepancy disc for every frame and wavelength.
    k = np.arange(count)+.5
    radius = SURFACES[0][2]*np.sqrt(k/count)
    angle = k*(np.pi*(3-np.sqrt(5)))
    return radius*np.cos(angle), radius*np.sin(angle)


@lru_cache(maxsize=None)
def steps(pair):
    reflections = iter(reversed(pair or ()))
    bounce = next(reflections,None)
    result = []
    for i in itinerary(pair):
        reflect = i==bounce
        if reflect:
            bounce = next(reflections,None)
        result.append((i,reflect))
    return tuple(result)


# Retain only shared branch points. Cache lifetime is one wavelength of one frame.
def branches():
    children = {}
    for pair in PAIRS:
        path = steps(pair)
        for j,step in enumerate(path):
            children.setdefault(path[:j],set()).add(step)
    return frozenset(k for k,v in children.items() if k and len(v)>1)


BRANCHES = branches()


def film_reflectance(ci, ni, nt, nm, thickness, index=1.38):
    """Unpolarized Airy reflectance of one lossless film, lengths in nm.

    The film index must lie between air and glass. These interfaces
    therefore have propagating film modes whenever the exit ray exists.
    """
    if not min(ni,nt) <= index <= max(ni,nt):
        raise ValueError('Film index must lie between the two medium indices')
    transverse2 = ni**2 * (1-ci**2)
    # Total reflection is known before evaluating the interface fractions.
    tir = transverse2>=nt**2
    transverse2 = np.where(tir,0.,transverse2)
    cf = np.sqrt(np.maximum(0.,1-transverse2/index**2))
    ct = np.sqrt(np.maximum(0.,1-transverse2/nt**2))
    phase = np.cos(4*np.pi*index*thickness*cf/nm)

    def power(a,b):
        cross = 2*a*b*phase
        return (a*a+b*b+cross)/(1+(a*b)**2+cross)

    s = power((ni*ci-index*cf)/(ni*ci+index*cf),
              (index*cf-nt*ct)/(index*cf+nt*ct))
    p = power((index*ci-ni*cf)/(index*ci+ni*cf),
              (nt*cf-index*ct)/(nt*cf+index*ct))
    return np.where(tir,1.,np.clip((s+p)*.5,0,1))


def trace(slope, pair, nm, count, fstop, blades, rotation, coating, *, film_nm=None, _cache=None):
    """Trace rays sampled on the front tangent plane. Return sensor hits and power."""
    x,y = samples(count)
    dx,dy,dz = np.array([*slope,1.])/np.sqrt(1+np.dot(slope,slope))
    z, throughput = 0., 1.
    media = indices(nm)
    forward = True
    path = steps(pair)
    first = 0
    shared = None
    if _cache is not None:
        for j in range(len(path)-1,0,-1):
            shared = _cache.get(path[:j])
            if shared is not None:
                first = j
                break
    stop = FOCAL*STOP_SCALE/(2*fstop)*np.sqrt(np.pi/(blades*np.tan(np.pi/blades)))
    for j in range(first,len(path)):
        i,reflect = path[j]
        vertex,r,limit,_ = SURFACES[i]
        if not r:
            t = (vertex-z)/dz
            x,y,z = x+t*dx,y+t*dy,z+t*dz
            # Only the annulus between incircle and circumcircle needs angles.
            radius2 = x*x+y*y
            valid = (t>=0)&(radius2<=limit**2)&(radius2<=(stop/np.cos(np.pi/blades))**2)
            edge = valid & (radius2>stop**2)
            step = 2*np.pi/blades
            phase = (np.arctan2(y[edge],x[edge])-np.deg2rad(rotation)+step/2)%step-step/2
            valid[edge] = np.sqrt(radius2[edge])*np.cos(phase)<=stop
            x,y,z,dx,dy,dz,throughput = (v[valid] for v in (x,y,z,dx,dy,dz,throughput))
            continue
        # Both outgoing paths share the intersection and Airy evaluation.
        if shared is not None:
            x,y,z,dx,dy,dz,throughput,forward,nx,ny,nz,ci,ratio,ct,reflectance = shared
            shared = None
        else:
            # Ray/sphere intersection. Select the cap containing the vertex.
            oz = z-vertex-r
            b = x*dx+y*dy+oz*dz
            det = b*b-(x*x+y*y+oz*oz-r*r)
            t = -b - np.sign(r)*(1 if forward else -1)*np.sqrt(np.maximum(det,0))
            x,y,z = x+t*dx,y+t*dy,z+t*dz
            valid = (det>=0)&(t>=-1e-9)&(x*x+y*y<=limit**2)
            if i==0 and np.isscalar(throughput):
                x,y,z = x[valid],y[valid],z[valid]
            else:
                x,y,z,dx,dy,dz,throughput = (v[valid] for v in (x,y,z,dx,dy,dz,throughput))
            if not x.size:
                return x,y,x
            factor = (1 if forward else -1)/r
            # Normal points into incident medium.
            nx,ny,nz = x*factor,y*factor,(z-vertex-r)*factor
            ci = np.clip(-(dx*nx+dy*ny+dz*nz),0,1)
            ni,nt = media[i:i+2] if forward else media[i:i+2][::-1]
            ratio = ni/nt
            k = 1-ratio**2*(1-ci**2)
            ct = np.sqrt(np.maximum(k,0))
            if film_nm is None:
                reflectance = np.where(k<=0,1.,coating*fresnel(ci,ct,ni,nt))
            else:
                reflectance = film_reflectance(ci,ni,nt,nm,film_nm)
            if _cache is not None and path[:j] in BRANCHES:
                _cache[path[:j]] = (x,y,z,dx,dy,dz,throughput,forward,nx,ny,nz,ci,ratio,ct,reflectance)
        if reflect:
            forward = not forward
            scale, shift = 1., 2*ci
            throughput = throughput*reflectance
        else:
            scale, shift = ratio, ratio*ci-ct
            throughput = throughput*(1-reflectance)
        dx,dy,dz = (scale*d+shift*n for d,n in zip((dx,dy,dz),(nx,ny,nz)))
        valid = ((dz if forward else -dz)>1e-8)&(throughput>0)
        x,y,z,dx,dy,dz,throughput = (v[valid] for v in (x,y,z,dx,dy,dz,throughput))
    t = (SENSOR-z)/dz
    return x+t*dx,y+t*dy,throughput


def ghost_layer(shape, source, *, count, bands, fstop, blades, rotation,
                coating=.65, film_nm=None, sensor_width=36., blur=1.35):
    """Irradiance per unit flux through the nominal on-axis entrance pupil.

    Project the nominal 36 mm format onto the output, equivalent to a
    uniformly scaled lens when the effective sensor size changes.
    """
    h,w = shape
    scale = w/sensor_width
    slope = (np.asarray(source)-[w/2,h/2])/(scale*FOCAL)
    total = np.zeros((h,w,3),np.float64)
    norm = np.zeros(3)
    projected = (1+np.dot(slope,slope))**-.5
    for nm in np.linspace(400,720,bands) if bands>1 else [550]:
        rgb = np.exp(-.5*((nm-np.array([610,545,475]))/49)**2)
        image = np.zeros((h,w))
        cache = {}
        for pair in PAIRS:
            x,y,power = trace(slope,pair,nm,count,fstop,blades,rotation,coating,film_nm=film_nm,_cache=cache)
            if not power.size:
                continue
            u,v = x*scale+w/2,y*scale+h/2
            a,b = np.floor(u).astype(int),np.floor(v).astype(int)
            for i,j in ((0,0),(1,0),(0,1),(1,1)):
                valid = (a+i>=0)&(a+i<w)&(b+j>=0)&(b+j<h)
                weights = power*(1-abs(u-a-i))*(1-abs(v-b-j))
                np.add.at(image,((b+j)[valid],(a+i)[valid]),weights[valid])
        # Zero irradiance contributes nothing at this wavelength.
        lit = np.flatnonzero(image)
        total.reshape(-1,3)[lit] += image.ravel()[lit,None]*rgb
        norm += rgb
    area_ratio = (SURFACES[0][2]*2*fstop/FOCAL)**2
    total *= area_ratio*projected/(count*norm)
    return cv.GaussianBlur(total.astype('f'),(0,0),blur*w/960,borderType=cv.BORDER_CONSTANT)
