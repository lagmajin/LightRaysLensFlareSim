"""Deterministic lens contamination in pupil and defocused surface coordinates."""
import cv2 as cv
import numpy as np


def masks(shape,seed):
    h,w=shape
    scale=w/960
    dirt,scratches=np.random.SeedSequence(seed).spawn(2)
    rng=np.random.default_rng(dirt)
    dust=np.zeros(shape,'f')
    for _ in range(660):
        x,y=rng.integers([w,h])
        radius=max(1,round(scale*(1+14*rng.random()**4)))
        cv.circle(dust,(x,y),radius,float(rng.uniform(.1,1)),-1)
    dust=cv.GaussianBlur(dust,(0,0),2.1*scale)
    smears=cv.resize(rng.random((13,22),dtype=np.float32),(w,h),interpolation=cv.INTER_CUBIC)
    dust=np.clip(dust+.32*smears**2,0,1)
    rng=np.random.default_rng(scratches)
    marks=np.zeros(shape,'f')
    for _ in range(260):
        center=rng.integers([w,h])
        angle=rng.normal(-.66,.11) if rng.random()<.72 else rng.uniform(0,np.pi)
        offset=np.array([np.cos(angle),np.sin(angle)])*scale*rng.uniform(7,83)
        cv.line(marks,tuple(np.int32(center-offset)),tuple(np.int32(center+offset)),
                float(rng.uniform(.15,1)),max(1,round(scale)))
    return dust,cv.GaussianBlur(marks,(0,0),max(.35,.75*scale))


def pupil_mask(dirt,scratches,seed):
    dust,marks=masks((320,320),seed)
    return (1-.88*dirt*dust)*(1-.95*scratches*marks)


def surface(shape,dirt,scratches,seed):
    dust,marks=masks(shape,seed)
    return dirt*(.018+.52*dust)+scratches*1.35*marks


def light_surface(plate,texture,source,flux,grid):
    x,y=grid
    # A fixed front element illuminated by a moving bright source.
    r2=((x-source[0])**2+(y-source[1])**2)/(plate.shape[1]*.24)**2
    field=texture/(1+r2)**2
    plate+=field[:,:,None]*(flux/800000).astype('f')


EFFECTS = ('fingerprint', 'oil', 'drops', 'fog', 'peeling')


class LensSurface:
    """Screen-space front element. Fixed maps are built once per shot."""
    def __init__(self, shape, seed):
        h,w = shape
        y,x = np.indices(shape,dtype='f')
        self.x,self.y = x,y
        streams = np.random.SeedSequence(seed).spawn(7)[2:]

        def noise(channel, rows, cols):
            rng = np.random.default_rng(streams[channel])
            return cv.resize(rng.random((rows,cols),dtype='f'),(w,h),
                             interpolation=cv.INTER_CUBIC).clip(0,1)

        # Curved friction ridges with broken contact patches.
        rng = np.random.default_rng(streams[0])
        self.prints = np.zeros(shape,'f')
        for cx,cy in ((.32,.47),(.66,.34)):
            a = rng.uniform(-.8,.8)
            u,v = x/w-cx,y/h-cy
            p = (u*np.cos(a)+v*np.sin(a)*h/w)*9
            q = (v*np.cos(a)-u*np.sin(a)*w/h)*4
            r = np.hypot(p+.22*np.sin(3*q),q)
            self.prints += np.clip(1-r,0,1)**.7*(.6+.4*np.cos(98*r))
        self.prints *= noise(0,32,64)
        # Reflection phase of a variable thickness film at three wavelengths.
        self.thickness = 130+570*noise(1,5,8)+35*noise(1,16,28)
        self.oil = np.stack([.5+.5*np.cos(4*np.pi*1.46*self.thickness/nm)
                             for nm in (620,540,455)],axis=2)
        self.fog = .26+.55*noise(3,5,9)+.12*noise(3,160,260)
        patches = .65*noise(4,10,17)+.25*noise(4,50,96)+.10*noise(4,180,320)
        self.peel = np.clip((patches-.60)*15,0,1)
        self.rim = np.clip(1-abs(patches-.63)*32,0,1)
        # Displacement and edge highlights for stationary water beads.
        height = np.zeros(shape,'f')
        rng = np.random.default_rng(streams[2])
        for _ in range(135):
            cx,cy = rng.integers([w,h])
            radius = w*(.003+.024*rng.random()**3)
            stretch = rng.uniform(1,1.45)
            roi = np.s_[max(0,cy-int(2*radius)):cy+int(2*radius)+1,
                        max(0,cx-int(2*radius)):cx+int(2*radius)+1]
            z = radius*(1-((x[roi]-cx)/radius)**2-((y[roi]-cy)/(radius*stretch))**2)
            np.maximum(height[roi],z,out=height[roi])
        z = cv.GaussianBlur(height,(0,0),1.)
        dy,dx = np.gradient(z)
        self.mx,self.my = x+dx*14,y+dy*14
        self.water = np.minimum(z,1)
        self.specular = np.maximum(0,.6*dx+.8*dy)**5

    def shade(self, image, source, power, uncoated_delta, levels):
        finger,oil,drops,fog,peel = levels
        out = image.copy()
        radius = image.shape[1]*.32
        light = power/(1+((self.x-source[0])**2+(self.y-source[1])**2)/radius**2)
        if finger:
            out += (light*self.prints*finger*2.5)[:,:,None]
        if oil:
            out += (light*oil*.45)[:,:,None]*self.oil
        if peel:
            out += peel*(self.peel[:,:,None]*uncoated_delta+
                         (light*(.13*self.peel+.24*self.rim))[:,:,None])
            np.maximum(out,0,out=out)
        if drops:
            warped = cv.remap(out,self.mx,self.my,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT)
            out += drops*(self.water[:,:,None]*(warped-out)+
                          (.34*self.specular*light)[:,:,None])
        if fog:
            # Limit solar clipping spill in this empirical diffusion layer.
            soft = cv.resize(np.minimum(out,8),None,fx=.25,fy=.25,interpolation=cv.INTER_AREA)
            blurred = cv.resize(cv.GaussianBlur(soft,(0,0),4),image.shape[1::-1])
            out += fog*self.fog[:,:,None]*(blurred-out+(.09+.55*light)[:,:,None])
        return out
