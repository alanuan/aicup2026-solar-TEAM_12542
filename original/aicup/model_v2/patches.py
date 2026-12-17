"""Panel-aligned patch statistics and deterministic training-only synthesis."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from common import vision

WIDTH, HEIGHT = 80, 120
ROWS, COLS = 12, 8


def quad(poly):
    q = np.asarray(vision.sampling_corners(poly), np.float32)
    if np.linalg.norm(q[1]-q[0])+np.linalg.norm(q[2]-q[3]) > np.linalg.norm(q[3]-q[0])+np.linalg.norm(q[2]-q[1]):
        q = np.roll(q, -1, axis=0)
    return q


def rectify(image, poly, jitter=None):
    q = quad(poly)
    if jitter is not None:
        q = q + jitter*(np.ptp(q, axis=0)+1)
    # Retain corner cells while avoiding the immediate black mask boundary.
    center = q.mean(axis=0)
    q = center + .965*(q-center)
    return np.asarray(image.transform((WIDTH, HEIGHT), Image.Transform.QUAD,
                      tuple(q[[0,3,2,1]].ravel()), Image.Resampling.BILINEAR))


def blur(x, radius):
    z = np.pad(x, ((0,0),(radius,radius),(radius,radius)), mode="edge")
    integral = np.pad(z.cumsum(1).cumsum(2), ((0,0),(1,0),(1,0)))
    k = 2*radius+1
    return (integral[:,k:,k:]+integral[:,:-k,:-k]-integral[:,k:,:-k]-integral[:,:-k,k:])/(k*k)


def cells(x):
    return x.reshape(-1,ROWS,10,COLS,10).transpose(0,1,3,2,4).reshape(-1,ROWS,COLS,100)


def features(chips):
    # Channels describe a patch, independent of its position in the panel.
    z = np.asarray(chips, np.float32) / 255.
    y = z[...,0]*.299+z[...,1]*.587+z[...,2]*.114
    cg = z[...,2]-z[...,0]
    patches = cells(y)
    avg = patches.mean(-1)
    med = np.median(avg,axis=(1,2),keepdims=True)
    b1,b3,b8 = [blur(y,k) for k in (1,3,8)]
    yy = np.pad(b1,((0,0),(3,3),(3,3)),mode='edge')
    # A compact bright defect persists along both axes, unlike a grid line.
    horiz = (yy[:,3:-3,:-6]+yy[:,3:-3,6:])*.5
    vert = (yy[:,:-6,3:-3]+yy[:,6:,3:-3])*.5
    spot = cells(b1-np.maximum(horiz,vert))
    gx=np.diff(y,axis=2,append=y[:,:,-1:]); gy=np.diff(y,axis=1,append=y[:,-1:,:])
    dx,dy=cells(gx),cells(gy)
    gxx=(dx*dx).mean(-1); gyy=(dy*dy).mean(-1); gxy=(dx*dy).mean(-1)
    high=cells(y-b1); medium=cells(b1-b8)
    cols=[avg, avg-med, avg-np.median(avg,axis=1,keepdims=True),avg-np.median(avg,axis=2,keepdims=True),
          patches.std(-1), cells(cg).mean(-1), cells(cg).std(-1), spot.max(-1),spot.mean(-1),
          medium.max(-1), medium.min(-1),medium.mean(-1), cells(b3-b8).max(-1),
          high.std(-1), high.max(-1), np.sqrt(gxx),np.sqrt(gyy),
          np.sqrt((gxx-gyy)**2+4*gxy**2)/(gxx+gyy+.00005),
          cells(b1).max(-1)-med, cells(b1).min(-1)-med,
          np.maximum(avg-np.minimum(np.roll(avg,1,1),np.roll(avg,-1,1)),0),
          np.maximum(avg-np.minimum(np.roll(avg,1,2),np.roll(avg,-1,2)),0)]
    return np.stack(cols,axis=-1).astype(np.float32)


def maps(image, polys, jitters=None):
    if not polys:
        return np.empty((0, ROWS, COLS, 22), np.float16)
    out=[]
    for i in range(0,len(polys),24):
        chips=[rectify(image,p,None if jitters is None else jitters[j]) for j,p in enumerate(polys[i:i+24],i)]
        out.append(features(chips).astype(np.float16))
    return np.concatenate(out)


def cause(mod, label, text):
    if label=="solar_panel":
        return 0
    if mod=="IR":
        if any(w in text for w in ("旁路","二極體","電池串","條狀","子串","繞流","串列","帶狀")): return 2
        if any(w in text for w in ("模組板破","模組板裂","板破","板裂","龜裂","面板破","板體","面板裂","板損","板材","板件","破損","破裂")): return 3
        return 1
    if any(w in text for w in ("外力","撞擊","衝擊","外物","外部物理")): return 2
    if any(w in text for w in ("導電","電流","內部","電性","貫穿","深及","不僅止","並非單純","已及於","不只","非僅","深層")): return 3
    return 1


def simulate(chip, mod, kind, rng):
    h,w=chip.shape[:2]
    yy,xx=np.mgrid[:h,:w]
    x=rng.uniform(.03,.97)*w; y=rng.uniform(.03,.97)*h
    base=chip.astype(np.float32); strength=rng.uniform(18,100)
    if mod=="IR":
        if kind==1:
            sx=rng.uniform(.025,.12)*w; sy=rng.uniform(.025,.12)*h
            blob=np.exp(-((xx-x)/sx)**4-((yy-y)/sy)**4)
            blob+=.32*np.exp(-((xx-x)/(2*sx))**2-((yy-y)/(2*sy))**2)
        elif kind==2:
            k=rng.integers(3); axis=xx/w if rng.random()<.75 else yy/h
            blob=((axis>=k/3.) & (axis<(k+1)/3.)).astype(float)
            blob+=.35*np.exp(-((xx-x)/3.)**2-((yy-y)/4.)**2)
        else:
            grid=rng.random((8,5)); cy,cx=rng.integers(8),rng.integers(5)
            gy,gx=np.mgrid[:8,:5]
            grid=(.35+.65*grid)*np.exp(-((gy-cy)/rng.uniform(1.3,3.5))**2-((gx-cx)/rng.uniform(1,2.8))**2)
            blob=np.asarray(Image.fromarray(grid.astype(np.float32)).resize((w,h),Image.Resampling.NEAREST))
        blob=np.asarray(Image.fromarray(blob.astype(np.float32)).resize((w,h)))
        base+=strength*blob[...,None]
    elif kind==1:
        # Surface chips and compact bright marks with occasional fine branches.
        mask=Image.new('L',(w,h)); d=ImageDraw.Draw(mask)
        for _ in range(rng.integers(1,5)):
            x,y=rng.uniform(.03,.97)*w,rng.uniform(.03,.97)*h
            size=rng.uniform(1.0,3.7)
            d.ellipse((x-size,y-size,x+size,y+size),fill=230)
            for _ in range(rng.integers(2,6)):
                angle=rng.uniform(0,2*np.pi); length=rng.uniform(2.,9.)
                d.line((x,y,x+length*np.cos(angle),y+length*np.sin(angle)),fill=150,width=1)
        base+=np.asarray(mask.filter(ImageFilter.GaussianBlur(.6)))[...,None]/255.*strength
    elif kind==2:
        mask=Image.new('L',(w,h));d=ImageDraw.Draw(mask)
        xy=np.c_[rng.normal(x,w*.21,9),rng.normal(y,h*.19,9)]
        theta=np.arctan2(xy[:,1]-y,xy[:,0]-x); d.polygon([tuple(p) for p in xy[np.argsort(theta)]],fill=255)
        alpha=np.asarray(mask.filter(ImageFilter.GaussianBlur(rng.uniform(.7,3.))))[...,None]/255.
        base+=alpha*rng.uniform(-62,48)
        d.line((x,y,x+rng.normal(0,15),y+rng.normal(0,20)),fill=255,width=1)
    else:
        # Copy local fragments with discontinuous grid phase and model fine fractures.
        mask=Image.new('L',(w,h)); d=ImageDraw.Draw(mask)
        for _ in range(rng.integers(4,12)):
            px,py=rng.uniform(0,w),rng.uniform(0,h);ang=rng.uniform(0,6.28)
            path=[(px,py)]
            for _ in range(rng.integers(2,7)):
                ang+=rng.normal(0,.45);px+=np.cos(ang)*rng.uniform(3,13);py+=np.sin(ang)*rng.uniform(3,13);path.append((px,py))
            d.line(path,fill=int(rng.integers(80,245)),width=1)
        if rng.random()<.8:
            x0,y0=rng.integers(0,w//2),rng.integers(0,h//2)
            ww,hh=rng.integers(w//5,w//2),rng.integers(h//6,h//2)
            fragment=np.roll(base,(rng.integers(2,7),rng.integers(2,7)),axis=(0,1))[y0:y0+hh,x0:x0+ww]
            base[y0:y0+hh,x0:x0+ww]=.5*base[y0:y0+hh,x0:x0+ww]+.5*fragment
        base+=np.asarray(mask.filter(ImageFilter.GaussianBlur(.4)))[...,None]/255.*strength
    return np.clip(base,0,255).astype(np.uint8)

def reason_family(mod,label,text):
    if label!="solar_panel" and mod=="IR":
        if "裂紋" in text and any(w in text for w in ("電池片","單片電池","該片電池")):return 4
        if any(w in text for w in ("破裂","板碎裂","板出現裂損")):return 3
    return cause(mod,label,text)
