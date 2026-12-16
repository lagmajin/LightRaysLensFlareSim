"""One-sided additive loss under the display curve in canal.display."""
import numpy as np


def linear_budget(levels):
    if not 0<=levels<255:
        raise ValueError('Expected a display tolerance in [0,255)')
    q=(levels/255.)**2.2
    return q/(.75*(1-q))


def bounded_halo(kernel,peak,levels):
    """Return a centered RGB crop, theoretical linear bound and hard-cut radius."""
    tolerance=linear_budget(levels)
    if not np.isfinite(peak) or peak<0:
        raise ValueError('Expected a finite nonnegative flux')
    n=len(kernel)//2
    if kernel.shape!=(2*n+1,2*n+1,3):
        raise ValueError('Expected odd square RGB kernel')
    if not levels or not peak:
        return kernel,0.,n
    # An L-infinity constraint is separable across discrete kernel samples.
    # Keep all sites which could exceed it, including off-axis outliers.
    values=kernel.max(axis=2).astype(float)*peak
    y,x=np.nonzero(values>tolerance)
    hard=int(max(abs(y-n).max(initial=0),abs(x-n).max(initial=0)))
    radius=min(n,hard+max(8,hard//6))
    if radius==n:
        return kernel,0.,hard
    # Smooth only samples outside the mandatory square. Never renormalize.
    v,u=np.ogrid[-n:n+1,-n:n+1]
    t=np.clip((np.maximum(abs(v),abs(u))-hard)/(radius-hard),0.,1.)
    mask=(1-t*t*(3-2*t)).astype('f')
    reduced=kernel*mask[:,:,None]
    bound=float(np.max(kernel.astype(float)-reduced)*peak)
    if bound>tolerance:
        return kernel,0.,hard
    crop=slice(n-radius,n+radius+1)
    return reduced[crop,crop].copy(),bound,hard
