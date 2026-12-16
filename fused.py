"""Optional CPU kernels. Build with make fused_hdr.so."""
import ctypes as ct
from pathlib import Path

import numpy as np

from canal import display


def thresholds():
    # Bracket each transition in the positive float32 bit ordering.
    bits=np.arange(32768,dtype=np.uint32)<<16
    hi=np.minimum(bits+65535,0x7f7fffff).astype(np.uint32)
    lo=np.minimum(bits,hi)
    codes=display(lo.view('f'))
    last=display(hi.view('f'))
    if np.any(last.astype(int)-codes>1):
        raise ValueError('Tone bins are too wide')
    for _ in range(16):
        mid=lo+(hi-lo)//2
        above=display(mid.view('f'))>codes
        hi=np.where(above,mid,hi)
        lo=np.where(above,lo,mid)
    # Rounding near saturation can make the upper endpoint one code lower.
    # Never increment an already saturated code (uint8 would wrap to 0).
    hi[last<=codes]=0xffffffff
    return codes,hi


class Fused:
    def __init__(self,sky,threads=3,simd=False):
        if not 1<=threads<=64 or sky.ndim!=3 or sky.shape[2]!=3 or not sky.size:
            raise ValueError('Expected RGB sky and 1..64 threads')
        self.threads=threads
        self.sky=np.ascontiguousarray(sky,dtype='f')
        self.codes,self.cut=thresholds()
        self.lib=ct.CDLL(str(Path(__file__).with_name('fused_hdr.so').resolve()))
        p,i,f=ct.c_void_p,ct.c_int,ct.c_float
        self.lib.gather.argtypes=[p,p,p,i,i,i,i,i,f,i]
        self.lib.encode.argtypes=[p,p,i,f,p,p,i]
        self.lib.develop.argtypes=[p,p,i,f,f,p,p,i]
        self.lib.pack_response.argtypes=[p,p,i,i]
        self.lib.develop_packed.argtypes=[p,p,i,p,p,p,i]
        self.lib.pack_response.restype=self.lib.develop_packed.restype=None
        self.lib.gather.restype=self.lib.encode.restype=self.lib.develop.restype=None

        self.simd=simd and bool(self.lib.has_avx2())
        if self.simd:
            self.lib.develop_vector.argtypes=[p,p,p,p,p,i,f,f,i]
            self.lib.develop_vector.restype=None
            # The 17th bit distinguishes a bin with no transition from 65535.
            cuts=np.where(self.cut==0xffffffff,65536,self.cut&65535)
            self.lut=((self.codes.astype(np.uint32)<<17)|cuts).astype(np.int32)

    def pack(self,planes):
        if (planes.ndim!=4 or planes.shape[0]!=3 or planes.shape[-1]!=3
            or planes.size>=2**31 or not planes.flags.c_contiguous
            or planes.dtype!=np.float32):
            raise ValueError('Expected three contiguous RGB float planes')
        out=np.empty(planes.shape[1:],'uint32')
        self.lib.pack_response(out.ctypes.data,planes.ctypes.data,out.size,self.threads)
        return out

    def packed_decoder(self,gain,scatter):
        if not 0<=gain<=10000 or not 0<=scatter<=1:
            raise ValueError('Invalid controls')
        def values(count,shift,bias):
            bits=np.arange(count-1,dtype=np.uint32)<<shift
            return np.r_[np.float32(0),(bits+(bias<<23)).view('f')]
        base=values(2048,17,111)
        ghost=values(1024,18,97)
        table=np.concatenate((base*(1-scatter),base*scatter,ghost*gain)).astype('f')
        def decode(words):
            if (words.dtype!=np.uint32 or words.ndim!=3 or words.shape[-1]!=3
                or words.size>=2**31 or not words.flags.c_contiguous):
                raise ValueError('Expected contiguous packed RGB')
            out=np.empty(words.shape,'uint8')
            if self.simd:
                self.lib.develop_vector(out.ctypes.data,None,words.ctypes.data,table.ctypes.data,
                                        self.lut.ctypes.data,out.size,0.,0.,self.threads)
                return out
            self.lib.develop_packed(out.ctypes.data,words.ctypes.data,out.size,
                table.ctypes.data,self.codes.ctypes.data,self.cut.ctypes.data,self.threads)
            return out
        return decode

    def develop(self,planes,gain,scatter):
        if (not 0<=gain<=10000 or not 0<=scatter<=1 or planes.ndim!=4
            or planes.shape[0]!=3 or planes.shape[-1]!=3 or planes.size>=2**31
            or not planes.flags.c_contiguous or planes.dtype!=np.float32):
            raise ValueError('Expected three contiguous RGB float planes and valid controls')
        out=np.empty(planes.shape[1:],'uint8')
        if self.simd:
            self.lib.develop_vector(out.ctypes.data,planes.ctypes.data,None,None,
                                    self.lut.ctypes.data,out.size,gain,scatter,self.threads)
            return out
        self.lib.develop(out.ctypes.data,planes.ctypes.data,out.size,gain,scatter,
                         self.codes.ctypes.data,self.cut.ctypes.data,self.threads)
        return out

    def gather(self,acc,maps,samples):
        h,w=acc.shape[:2]
        grids=np.ascontiguousarray(maps,dtype='f')
        if (not len(grids) or h%4 or w%4 or grids.shape[1:]!=(2,h//4+1,w//4+1)
            or acc.shape!=(h,w,3) or acc.dtype!=np.float32 or not acc.flags.c_contiguous
            or not acc.flags.writeable or acc.size>=2**31 or self.sky.size>=2**31
            or grids.size>=2**31):
            raise ValueError('Incompatible grid or output buffer')
        self.lib.gather(acc.ctypes.data,self.sky.ctypes.data,grids.ctypes.data,h,w,
                        *self.sky.shape[:2],len(grids),samples/len(grids),self.threads)

    def encode(self,acc,samples):
        src=np.ascontiguousarray(acc,dtype='f')
        if src.size>=2**31 or samples<=0:
            raise ValueError('Invalid size or exposure')
        out=np.empty(src.shape,'uint8')
        self.lib.encode(out.ctypes.data,src.ctypes.data,src.size,samples,
                        self.codes.ctypes.data,self.cut.ctypes.data,self.threads)
        return out


def nodes(samples,shutter):
    """Two equal-weight nodes matching the discrete shutter through degree 3."""
    s=np.sqrt((1-1/samples**2)/12)*shutter/360
    return (-s,s)
