import ctypes as ct
import os,subprocess,sys
import numpy as np
from PIL import Image
from common import HERE,vision
from patches import quad
W,H=120,180
LIB=HERE/'.build'/('detail'+vision.LIB.suffix)
FUNC=None


def build():
    src=HERE/'detail.cpp'
    if not LIB.exists() or LIB.stat().st_mtime<src.stat().st_mtime:
        LIB.parent.mkdir(exist_ok=True)
        subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-shared','-fPIC',str(src),'-o',str(LIB)],check=True)


def encode_tiles(a):
    global FUNC
    if FUNC is None:
        FUNC=ct.CDLL(str(LIB)).signature
        FUNC.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_int,ct.c_void_p];FUNC.restype=None
    a=np.ascontiguousarray(a,dtype=np.uint8).reshape(-1,H,W)
    out=np.empty((len(a),132),np.float32)
    FUNC(a.ctypes.data,len(a),W,H,out.ctypes.data)
    if not np.isfinite(out).all():raise ValueError("Nonfinite high-resolution signature")
    return out


def encode(image,polys):
    a=np.empty((len(polys),H,W),np.uint8);gray=image.convert('L')
    for i,p in enumerate(polys):
        q=quad(p);c=q.mean(0);q=c+.945*(q-c)
        a[i]=np.asarray(gray.transform((W,H),Image.Transform.QUAD,tuple(q[[0,3,2,1]].ravel()),Image.Resampling.BILINEAR))
    return encode_tiles(a)


def relative(x,reference=None):
    if not len(x):return np.empty((0,396),np.float32)
    if reference is None:reference=x
    med=np.median(reference,0);mad=np.median(abs(reference-med),0)
    z=np.clip((x-med)/np.maximum(mad*1.4826,np.maximum(.008,.06*abs(med))),-14,14)
    return np.column_stack([x,z,abs(z)]).astype(np.float32)
