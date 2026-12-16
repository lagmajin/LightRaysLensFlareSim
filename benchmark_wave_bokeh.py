"""Compare the radial PSF of the geometric and scalar-wave aberration models."""
import argparse
import json
from time import perf_counter
import numpy as np

from pupil_rays import Prescription
from rack_focus import shot, radius, NEAR, FAR
from wave_bokeh import compare


MODELS={
    'ideal':Prescription(),
    'soft':Prescription(720),
    'rim':Prescription(-720),
    'axial':Prescription(axial=180),
    'ripple':Prescription(ripple=.36,rings=6),
    'mixed':Prescription(620,135,.24,5),
    'stress':Prescription(-1200,350,.65,12),
}
WAVELENGTHS=(.62,.55,.465)


def evaluate(name,fstop,samples=4096,frames=150):
    if frames<2 or samples<4096:
        raise ValueError('Need >= 2 frames and >= 4096 radial samples')
    lens=MODELS[name]
    path=np.array([[radius(z,shot(t)[0],fstop) for z in (NEAR,FAR)]
                   for t in np.linspace(0,1,frames)])
    distances,index=np.unique(path.ravel(),return_inverse=True)
    row=dict(name=name,fstop=fstop,frames=frames,samples=samples)
    for c,wavelength in enumerate(WAVELENGTHS):
        start=perf_counter()
        a,b,total=compare(distances,lens,c,wavelength,fstop,samples)
        error=np.abs(a-b).sum(axis=0)[index].reshape(frames,2)
        # Check the largest error and both ends against finer radial quadrature.
        selected=np.unique([0,len(distances)-1,np.argmin(np.abs(distances)),
                            np.abs(a-b).sum(axis=0).argmax()])
        fine,_,_=compare(distances[selected],lens,c,wavelength,fstop,samples*2,steps=8)
        row['RGB'[c]]=dict(mean_l1=float(error.mean()),max_l1=float(error.max()),
                          near_l1=float(error[:,0].mean()),far_l1=float(error[:,1].mean()),
                          max_abs_energy_error=float(np.max(np.abs(total-1))),
                          quadrature_change=float(np.max(np.abs(fine-a[:,selected]).sum(axis=0))),
                          seconds=perf_counter()-start)
    return row


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS))
    parser.add_argument('--fstop',type=float,nargs='+',default=[1.2,2.8])
    args=parser.parse_args()
    for f in args.fstop:
        for key in args.models:
            print(json.dumps(evaluate(key,f)),flush=True)
