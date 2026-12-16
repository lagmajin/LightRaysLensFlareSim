from pathlib import Path
import unittest
import numpy as np

from pupil_render import RayScene, pupil, Prescription
from rack_focus import NEAR,FAR


def sample(src,x,y):
    i=np.floor(x).astype(int)
    j=np.floor(y).astype(int)
    u=(x-i)[:,:,None]
    v=(y-j)[:,:,None]
    return ((1-v)*((1-u)*src[j,i]+u*src[j,i+1])
            +v*((1-u)*src[j+1,i]+u*src[j+1,i+1]))


def reference(bg,fg,pad,center,table,clip):
    """Brute force, pixel by pixel against both masks."""
    h,w=bg.shape[0]-2*pad,bg.shape[1]-2*pad
    post=fg.shape[1]-3
    y,x=np.mgrid[:h,:w]
    area=np.zeros((h,w,1))
    result=np.zeros((h,w,3))
    for u,v,bx,by,fx,fy in table:
        valid=((clip*(2*x+1-w)/w-u)**2+(clip*(2*y+1-h)/w-v)**2<=1.12**2)[:,:,None]
        near=x-center+post/2+fx
        alpha=np.clip(.5+np.minimum(near,post-near),0,1)[:,:,None]
        a=sample(fg,np.clip(near+1,.5,post+1.5),y+pad+fy)
        b=sample(bg,x+pad+bx-(center-w/2)*NEAR/FAR,y+pad+by)
        result+=valid*(alpha*a+(1-alpha)*b)
        area+=valid
    return result/area


@unittest.skipUnless(Path(__file__).with_name('pupil_native.so').exists(),'make pupil_native.so')
class RenderTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(222)
        self.bg=rng.random((120,135,3),dtype=np.float32)
        self.fg=rng.random((120,14,3),dtype=np.float32)
        self.scene=RayScene(self.bg,self.fg,50)

    def test_matches_reference(self):
        p=pupil(193,7,19)
        for focus,c,clip in [(NEAR,4.,0.),(FAR,14.77,.8),(.7,31.4,.62),(.7,-11,.6)]:
            rays=np.column_stack((p,*Prescription(450).rays(p,focus)))
            out=self.scene.integrate(rays,c,clip)
            ref=reference(self.bg,self.fg,50,c,rays,clip)
            np.testing.assert_allclose(out,ref,atol=2e-6)

    def test_rgb_planes(self):
        points=pupil(127)
        model=Prescription(spherical=-350,axial=150)
        actual=self.scene.linear(.74,13.,model,count=127)
        for c in range(3):
            data=np.column_stack((points,*model.rays(points,.74,1.2,c)))
            want=reference(self.bg,self.fg,50,13.,data,.62)
            np.testing.assert_allclose(actual[:,:,c],want[:,:,c],atol=2e-6)

    def test_vectorization(self):
        for focus in (NEAR,.77,FAR):
            args=(focus,10.25,Prescription(780,-210,.33,5),613)
            base=self.scene.linear(*args,vectorize=False,threads=1)
            wide=self.scene.linear(*args,vectorize=True,threads=3)
            np.testing.assert_array_equal(base,wide)

    def test_bad_inputs(self):
        for x in (np.nan,500.,-500.):
            with self.assertRaises(ValueError):
                self.scene.integrate([[0.,0.,0.,0.,0.,x]],18.)
        with self.assertRaises(ValueError):
            self.scene.integrate(np.zeros((13,5)),0.)


class MetricTests(unittest.TestCase):
    def test_summary(self):
        from benchmark_pupil import summary
        rows=[dict(index=i,reference_ms=2.,mode=dict(ms=1.,mae=i,maximum=i+2,
              over2=.5,delta=1. if i else None)) for i in range(3)]
        result=summary(rows)
        self.assertEqual(result['mode']['peak_frame'],2)
        self.assertEqual(result['mode']['mae'],1.)
        self.assertEqual(result['mode']['delta'],1.)
        with self.assertRaises(ValueError):
            summary(rows[1:])
