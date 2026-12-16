"""Linear HDR solar-disc integration for the Venice pan."""
import argparse
from functools import partial
from contextlib import ExitStack
import hashlib
from pathlib import Path
import tempfile
import os
from concurrent.futures import ProcessPoolExecutor
import json
import subprocess
from time import perf_counter

import cv2 as cv
import numpy as np

from loss_budget import bounded_halo
import ghost_modes
from pyramid import GhostPyramid
from transport import RayBundle
from canal import F, H, N, W, camera, display, key
from wear import EFFECTS, LensSurface, light_surface, pupil_mask, surface
from daylight import diffraction, illuminate


def separate(hdr, floor=50.):
    """Detach the connected solar core, retaining the surrounding sky."""
    h,w=hdr.shape[:2]
    peak=hdr.max(axis=2)
    sy,sx=np.unravel_index(peak.argmax(),peak.shape)
    if peak[sy,sx]<=floor:
        raise ValueError('No solar core above the radiance threshold')
    _,labels=cv.connectedComponents((peak>floor).astype('uint8'))
    y,x=np.where(labels==labels[sy,sx])
    sky=hdr.copy()
    sky[y,x]*=(floor/peak[y,x])[:,None]
    # Exact equirectangular texel solid angle, then on-axis pixel units.
    lat=(.5-(y+.5)/h)*np.pi
    omega=(2*np.pi/w)*2*np.sin(np.pi/(2*h))*np.cos(lat)
    weights=(hdr[y,x]-sky[y,x])*omega[:,None]*F**2
    lon=(x-sx)*2*np.pi/w
    return sky,(sy,sx),((.5-(sy+.5)/h)*np.pi), (lon,lat,weights)


def halo(radius=300, width=12.):
    """Empirical power-law wings with unit integral per channel."""
    y,x=np.mgrid[-radius:radius+1,-radius:radius+1]
    a=(1+(x*x+y*y)/width**2)**-1.35
    return np.repeat((a/a.sum()).astype('f')[:,:,None],3,axis=2)


def disc(directions,yaw,pitch):
    lon,lat,weights=directions
    u=np.cos(lat)*np.sin(yaw+lon)
    z=np.cos(lat)*np.cos(yaw+lon)
    v=np.sin(lat)*np.cos(pitch)-z*np.sin(pitch)
    d=np.sin(lat)*np.sin(pitch)+z*np.cos(pitch)
    if np.any(d<=0):
        raise ValueError('Solar disc outside the forward hemisphere')
    # Perspective solid-angle Jacobian d^-3 times cos^4 illumination.
    return W/2+F*u/d,H/2-F*v/d,weights*d[:,None]


def deposit(shape,x,y,rgb):
    """Bilinear forward splat. Do not renormalize clipped light."""
    h,w=shape
    a,b=np.floor(x).astype(int),np.floor(y).astype(int)
    out=np.zeros((h,w,3),'f')
    for i,j in ((0,0),(1,0),(0,1),(1,1)):
        keep=(a+i>=0)&(a+i<w)&(b+j>=0)&(b+j<h)
        coeff=(1-abs(x-a-i))*(1-abs(y-b-j))
        np.add.at(out,((b+j)[keep],(a+i)[keep]),(rgb*coeff[:,None])[keep])
    return out


def finite_psf(kernel,points,source):
    # Local footprint changes with field angle. Filter the symmetric PSF
    # with the projected source as a small flipped convolution kernel.
    x,y,power=points
    offset=np.rint(source).astype(int)
    dx,dy=x-offset[0],y-offset[1]
    r=int(np.ceil(max(abs(dx).max(),abs(dy).max())))
    stamp=deposit((2*r+1,2*r+1),dx+r,dy+r,power)
    out=np.empty_like(kernel)
    for k in range(3):
        out[:,:,k]=cv.filter2D(kernel[:,:,k],-1,stamp[::-1,::-1,k],borderType=cv.BORDER_CONSTANT)
    return offset,np.maximum(out,0)


def shade_halo(layer,source,kernel,flux,reference_radius=None):
    # Scalar spatial response times an RGB vector is exactly rank one.
    x,y=source
    r=kernel.shape[0]//2
    a,b=max(0,int(x)-r-1),min(layer.shape[1],int(x)+r+3)
    d,e=max(0,int(y)-r-1),min(layer.shape[0],int(y)+r+3)
    if a<b and d<e:
        mat=np.float32([[1,0,x-a-r],[0,1,y-d-r]])
        if reference_radius is not None and reference_radius!=r:
            # Preserve the original float32 phase before the integer crop shift.
            R=reference_radius
            left,top=max(0,int(x)-R-1),max(0,int(y)-R-1)
            mat=mat.astype(float)
            mat[0,2]=float(np.float32(x-left-R))+(left-a+R-r)
            mat[1,2]=float(np.float32(y-top-R))+(top-d+R-r)
        shifted=cv.warpAffine(kernel,mat,(b-a,e-d))
        if kernel.ndim==2:
            layer[d:e,a:b]+=cv.transform(shifted,np.float32(flux).reshape(3,1))
        else:
            layer[d:e,a:b]+=shifted*flux


def integrate_core(layer,kernel,exposures,scale):
    # Translation and convolution commute. Group equal integer origins so
    # even the finite support crop is identical to the per-sample version.
    for origin,parts in exposures.items():
        points=tuple(np.concatenate(axis) for axis in zip(*parts))
        pos,core=finite_psf(kernel,points,origin)
        illuminate(layer,pos,core,scale)


TRACERS={'numpy':1,'bundle':1,'split3':3,'split4':4}


def trace_key(params,tracer):
    if tracer=='numpy':
        return key(params)
    import bundle_trace
    return bundle_trace.key(params,strata=TRACERS[tracer])


def cached_key(job,tracer='numpy'):
    params,folder=job
    if folder is None:
        return trace_key(params,tracer)
    path=folder/f'{params[0]}-{params[2]}.npy'
    try:
        layer=np.load(path,allow_pickle=False)
        if layer.shape==(H,W,3) and layer.dtype==np.float32 and np.isfinite(layer).all():
            return layer
    except (OSError,ValueError,EOFError):
        pass
    layer=trace_key(params,tracer)
    with tempfile.NamedTemporaryFile(dir=folder,delete=False) as tmp:
        np.save(tmp,layer)
    os.replace(tmp.name,path)
    return layer


def prepared_key(job,tracer,correction):
    # Cache raw images only. Changes of learned weights cannot stale the cache.
    result=cached_key(job,tracer)
    if correction!='none':
        from spectral_filter import restore
        return restore(result,TRACERS[tracer],correction)
    return result


def render(args, capture=None, basis=None):
    with ExitStack() as resources:
        _render(args,capture,basis,resources)


def _render(args,capture,basis,resources):
    start=perf_counter()
    hdr=cv.imread(args.hdr,cv.IMREAD_UNCHANGED)
    if hdr is None or hdr.dtype!=np.float32 or hdr.ndim!=3 or hdr.shape[2]!=3:
        raise ValueError('Expected a float RGB panorama')
    sky,(sy,sx),latitude,directions=separate(hdr[:,:,::-1])
    h,w=sky.shape[:2]
    keys=list(range(0,N-1,args.key_step))+[N-1]
    levels=tuple(getattr(args,e) for e in EFFECTS)
    compare=args.compare_surface
    lens=LensSurface((H,W),args.seed) if compare or any(levels) else None
    bare=None
    mode=getattr(args,'ghost_mode','full')
    if mode!='full' and (not args.fast or compare or args.peeling or getattr(args,'effect_levels',0)):
        raise ValueError('Ghost modes need --fast without peeling, surface comparison or joint budget')
    spatial=mode in ('haar','dct')
    anchors=list(range(len(keys)))
    if mode in ('linear','motion','cubic','residual'):
        anchors=anchors[:-1:2]+[len(keys)-1]
    tracer=getattr(args,'tracer','numpy')
    if tracer not in TRACERS:
        raise ValueError('Unknown ray tracer')
    if tracer!='numpy':
        import bundle_trace
        bundle_trace.library()
        native_mode=bundle_trace.simd_mode()
    correction=getattr(args,'spectral_filter','none')
    if correction!='none' and (TRACERS[tracer]==1 or compare or args.peeling):
        raise ValueError('Spectral restoration requires split3 or split4 with a fixed 100 nm film')
    load_key=partial(prepared_key,tracer=tracer,correction=correction)
    folder=None
    if args.cache:
        digest=hashlib.sha256(repr((float(latitude),W,H,N,F,np.__version__,cv.__version__)).encode())
        names=['canal.py','lens.py']
        if tracer!='numpy':
            digest.update(tracer.encode())
            digest.update(bytes([native_mode]))
            names.extend(['bundle_trace.py','ray_bundle.c','ray_bundle.so'])
        for name in names:
            digest.update(Path(__file__).with_name(name).read_bytes())
        folder=Path(args.cache)/digest.hexdigest()
        folder.mkdir(parents=True,exist_ok=True)
    jobs=[((keys[i],latitude,100.),folder) for i in anchors]
    streaming=getattr(args,'stream_keys',False)
    if streaming:
        from key_window import KeyWindow
        if mode!='full' or compare or args.peeling or getattr(args,'effect_levels',0):
            raise ValueError('Streaming needs full keys, no joint budget, comparison or peeling')
        pool=resources.enter_context(ProcessPoolExecutor(3))
        layers=KeyWindow(pool,load_key,jobs)
    else:
        with ProcessPoolExecutor(4) as pool:
            layers=list(pool.map(load_key,jobs))
            if compare or args.peeling:
                bare=list(pool.map(load_key,[((i,latitude,0.),folder) for i in keys]))
    transform_start=perf_counter()
    if spatial:
        layers=[ghost_modes.compress(a,mode) for a in layers]
    elif mode in ('linear','motion','cubic','residual'):
        layers=ghost_modes.reconstruct(keys,anchors,layers,mode)
    transform_s=perf_counter()-transform_start
    texture=mask=None
    if args.dirt or args.scratches:
        mask=pupil_mask(args.dirt,args.scratches,args.seed)
        texture=surface((H,W),args.dirt,args.scratches,args.seed)
    kernel=diffraction(rotation=12,transmission=mask)
    levels_limit=getattr(args,'halo_levels',0)
    # d is a direction cosine in (0,1]. Bound all shutter samples at once.
    peak=float(np.maximum(directions[2],0).sum(axis=0).max())*args.scatter
    wings=halo()
    original_radius=len(wings)//2
    plan=None
    budget=getattr(args,'effect_levels',0)
    if budget:
        if not args.fast or bare is not None or levels_limit or lens is not None:
            raise ValueError('Use --effect-levels with --fast and without halo or surface overrides')
        flux_limit=np.maximum(directions[2],0).sum(axis=0)*args.gain
        plan=GhostPyramid(layers,flux_limit,wings,peak,budget,args.samples)
        wings,loss,hard=plan.halo
        if plan.factor>1:
            del layers
    else:
        wings,loss,hard=bounded_halo(wings,peak,levels_limit)
    if args.transport:
        wings=wings[:,:,0].copy()
    y,x=np.mgrid[:H,:W].astype('f')
    u,v=(x-W/2)/F,(H/2-y)/F
    if args.fast:
        # Include right/bottom endpoints so interpolation never clamps the last cell.
        gy,gx=np.mgrid[:H+1:4,:W+1:4].astype('f')
        u,v=(gx-W/2)/F,(H/2-gy)/F
        grid=cv.convertMaps(x/4,y/4,cv.CV_16SC2)
    fusion=getattr(args,'fusion','off')
    engine=None
    if fusion!='off':
        if not args.fast or not args.transport or texture is not None or lens is not None:
            raise ValueError('Fusion needs --fast --transport without surface effects')
        from fused import Fused
        engine=Fused(sky,getattr(args,'threads',3))
    if basis is not None and (not engine or mode!='full' or budget or levels_limit):
        raise ValueError('Response baking requires fusion and uncompressed effects')
    ready=perf_counter()
    flux=[]
    cmd=['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1920x720' if compare else f'{W}x{H}',
         '-r','30','-i','-','-c:v','libx264','-crf','14','-pix_fmt','yuv420p',
         '-movflags','+faststart',args.output]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
        for frame in range(N):
            acc=np.zeros((H,W,3),'f')
            if basis is not None:
                scattered=np.zeros_like(acc)
            maps=[]
            energy=0.
            weights={}
            exposures={}
            if args.transport and frame%8==0:
                anchor=camera(frame+3.5,latitude)[1]
                bundle=RayBundle(u,v,anchor)
            delta=np.zeros_like(acc) if bare is not None else 0.
            for k in range(args.samples):
                t=frame+((k+.5)/args.samples-.5)*args.shutter/360
                yaw,pitch,source,depth=camera(t,latitude)
                if engine:
                    plate=acc
                    if fusion=='full' or args.samples<=2:
                        lon,lat=bundle.angles(yaw,pitch)
                        maps.append((sx+lon*w/(2*np.pi),h*(.5-lat/np.pi)-.5))
                else:
                    if args.transport:
                        lon,lat=bundle.angles(yaw,pitch)
                        mx=sx+lon*w/(2*np.pi)
                        my=h*(.5-lat/np.pi)-.5
                    else:
                        forward=np.cos(pitch)-v*np.sin(pitch)
                        up=np.sin(pitch)+v*np.cos(pitch)
                        mx=sx+(np.arctan2(u,forward)-yaw)*w/(2*np.pi)
                        my=h*(.5-np.arctan2(up,np.hypot(u,forward))/np.pi)-.5
                    if args.fast:
                        mx=cv.remap(mx.astype('f'),*grid,cv.INTER_LINEAR)
                        my=cv.remap(my.astype('f'),*grid,cv.INTER_LINEAR)
                    plate=cv.remap(sky,mx.astype('f',copy=False),my.astype('f',copy=False),cv.INTER_LINEAR,borderMode=cv.BORDER_WRAP)
                points=disc(directions,yaw,pitch)
                total=points[2].sum(axis=0)
                energy+=total.mean()
                if args.transport:
                    origin=tuple(np.rint(source).astype(int))
                    exposures.setdefault(origin,[]).append(points)
                else:
                    pos,core=finite_psf(kernel,points,source)
                    illuminate(plate,pos,core,1-args.scatter)
                if basis is not None:
                    shade_halo(scattered,source,wings,total,original_radius)
                elif args.scatter:
                    shade_halo(plate,source,wings,total*args.scatter,original_radius)
                j=min(max(0,int(t//args.key_step)),len(keys)-2)
                f=np.clip((t-keys[j])/(keys[j+1]-keys[j]),0,1)
                if args.fast:
                    # Integrate RGB coefficients before touching the full-frame layers.
                    for idx,coeff in ((j,1-f),(j+1,f)):
                        weights[idx]=weights.get(idx,0)+total*((1. if basis is not None else args.gain)*coeff)
                else:
                    ghost=cv.addWeighted(layers[j],1-f,layers[j+1],f,0)
                    plate+=ghost*(total*args.gain).astype('f')
                    if bare is not None:
                        untreated=cv.addWeighted(bare[j],1-f,bare[j+1],f,0)
                        delta+=(untreated-ghost)*(total*args.gain/args.samples).astype('f')
                if texture is not None:
                    light_surface(plate,texture,source,total,(x,y))
                if not engine:
                    acc+=plate
            if engine:
                if not maps:
                    from fused import nodes
                    for offset in nodes(args.samples,args.shutter):
                        yaw,pitch,_,_=camera(frame+offset,latitude)
                        lon,lat=bundle.angles(yaw,pitch)
                        maps.append((sx+lon*w/(2*np.pi),h*(.5-lat/np.pi)-.5))
                engine.gather(acc,maps,args.samples)
            if basis is not None:
                scattered+=acc
                integrate_core(acc,kernel,exposures,1.)
                ghosts=np.zeros_like(acc)
                for idx,rgb in weights.items():
                    ghosts+=cv.multiply(layers[idx],tuple(map(float,rgb)))
                planes=np.stack((acc,scattered,ghosts))
                planes/=args.samples
                basis(frame,planes)
                rgb=engine.develop(planes,args.gain,args.scatter)
                if capture is not None:
                    capture(rgb)
                p.stdin.write(rgb)
                flux.append(energy/args.samples)
                continue
            if exposures:
                integrate_core(acc,kernel,exposures,1-args.scatter)
            if spatial:
                ghost_modes.compose(acc,weights,layers,mode)
                weights.clear()
            if plan and plan.factor>1:
                plan.add(acc,weights)
                weights.clear()
            for idx,rgb in weights.items():
                acc+=cv.multiply(layers[idx],tuple(map(float,rgb)))
                if bare is not None:
                    delta+=cv.multiply(bare[idx]-layers[idx],tuple(map(float,rgb/args.samples)))
            flux.append(energy/args.samples)
            if engine:
                rgb=engine.encode(acc,args.samples)
                if capture is not None:
                    capture(rgb)
                p.stdin.write(rgb)
                continue
            image=acc/args.samples
            if lens is not None:
                center=camera(frame,latitude)[2]
                def shade(values):
                    return lens.shade(image,center,flux[-1]/750000,delta,values)
                if compare:
                    tiles=[]
                    for name,values in zip(('clean',*EFFECTS),[(0,)*5,*np.eye(5)]):
                        tile=cv.resize(display(shade(values)),(640,360),interpolation=cv.INTER_AREA)
                        cv.rectangle(tile,(12,316),(190,351),(20,24,32),-1)
                        cv.putText(tile,name.upper(),(23,341),cv.FONT_HERSHEY_SIMPLEX,.65,
                                   (245,245,245),1,cv.LINE_AA)
                        tiles.append(tile)
                    p.stdin.write(np.vstack((np.hstack(tiles[:3]),np.hstack(tiles[3:]))))
                    continue
                image=shade(levels)
            rgb=display(image)
            if capture is not None:
                capture(rgb)
            p.stdin.write(rgb)
        p.stdin.close()
        if p.wait():
            raise RuntimeError('Encoding failed')
    print(json.dumps(dict(samples=args.samples,frames=N,setup_s=ready-start,
        tracer=tracer,spectral_filter=correction,mode=mode,traced_keys=len(anchors),transform_s=transform_s,
        stream_keys=streaming,window_peak=layers.peak if streaming else None,
        ghost_scale=plan.factor if plan else (4 if spatial else 1),ghost_levels=plan.g if plan else 0,
        detail_fraction=plan.fraction if plan else 0,
        halo_radius=len(wings)//2,hard_radius=hard,linear_loss_bound=loss,
        render_s=perf_counter()-ready,max_flux_step=float(np.max(np.abs(np.diff(flux)))/np.mean(flux)),
        solar_texels=len(directions[0]),incident_rgb=directions[2].sum(axis=0).tolist())))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('hdr')
    parser.add_argument('output')
    parser.add_argument('--cache',help='Directory for reusable ghost layers')
    parser.add_argument('--fast',action='store_true',help='Interpolate projection on a four-pixel grid')
    parser.add_argument('--effect-levels',type=int,default=0,choices=range(65),metavar='0..64',
                        help='Joint halo and ghost display tolerance, requires --fast')
    parser.add_argument('--halo-levels',type=int,default=0,
                        help='Allowed halo loss in 8-bit display levels before surface effects (0..254)')
    parser.add_argument('--scatter',type=float,default=.025)
    parser.add_argument('--gain',type=float,default=30.)
    parser.add_argument('--samples',type=int,default=4)
    parser.add_argument('--shutter',type=float,default=180.)
    parser.add_argument('--dirt',type=float,default=0.)
    parser.add_argument('--scratches',type=float,default=0.)
    parser.add_argument('--seed',type=int,default=881)
    for name in EFFECTS:
        parser.add_argument('--'+name,type=float,default=0.)
    parser.add_argument('--compare-surface',action='store_true')
    parser.add_argument('--transport',action='store_true',help='Reuse ray derivatives and group solar footprints')
    parser.add_argument('--fusion',choices=['off','full','pair'],default='off',
                        help='Fused CPU projection and tone mapping (make fused_hdr.so)')
    parser.add_argument('--threads',type=int,default=3,help='OpenMP workers for fusion')
    parser.add_argument('--ghost-mode',choices=['full','haar','dct','linear','motion','cubic','residual'],default='full',
                        help='Experimental ghost approximation (requires --fast for non-full modes)')
    parser.add_argument('--tracer',choices=tuple(TRACERS),default='numpy',
                        help='Triplet backend. Native modes require make ray_bundle.so')
    parser.add_argument('--spectral-filter',choices=['none','linear','neural'],default='none',
                        help='Restore split3 or split4 ghost keys before temporal interpolation')
    parser.add_argument('--stream-keys',action='store_true',
                        help='Overlap full ghost key preparation with rendering using a bounded window')
    parser.add_argument('--key-step',type=int,default=6,help='Ghost tracing interval in frames')
    args=parser.parse_args()
    if not 0<=args.halo_levels<255:
        parser.error('Halo levels must be in [0,254]')
    if not 1<=args.key_step<N:
        parser.error('Invalid ghost interval')
    if not all(0<=getattr(args,e)<=1 for e in EFFECTS):
        parser.error('Surface amounts must lie in [0,1]')
    if args.compare_surface and any(getattr(args,e) for e in EFFECTS):
        parser.error('Comparison uses fixed surface settings')
    if not (0<=args.dirt<=1 and 0<=args.scratches<=1 and args.seed>=0):
        parser.error('Use dirt and scratches in [0,1] and a nonnegative seed')
    if not (0<=args.scatter<=1 and 1<=args.samples<=64 and 0<=args.shutter<=360 and 0<=args.gain<=10000):
        parser.error('Invalid exposure parameters')
    render(args)
