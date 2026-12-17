"""Learn the reliability of a predicted module outline using image borders and paired geometry."""
import numpy as np
from common import data, vision, Forest
from dataset import load_polys
from geometry2 import bounds, improve
from predict2 import pair_indices
from high_model import save


def border_evidence(image, polys):
    gray=np.asarray(image.convert('L'),np.float32)
    h,w=gray.shape
    result=[]
    for p in polys:
        a,b=p,np.roll(p,-1,axis=0)
        dx=b-a
        normal=np.column_stack((-dx[:,1],dx[:,0]))/np.maximum(np.linalg.norm(dx,axis=1)[:,None],.01)
        points=a[:,None,:]+dx[:,None,:]*np.linspace(.1,.9,17)[None,:,None]
        samples=[]
        for offset in (-5,-2,0,2,5):
            xy=np.rint(points+normal[:,None,:]*offset).astype(int)
            samples.append(gray[xy[...,1].clip(0,h-1),xy[...,0].clip(0,w-1)])
        outside,outer,mid,inner,inside=samples
        signals=[(inside>12).mean(1),(outside<12).mean(1),np.abs(outer-inner).mean(1),
                 np.maximum(0,.5*(inner+outer)-mid).mean(1),np.abs(inside-outside).mean(1)]
        result.append(np.array([[x.min(),np.median(x),x.max()] for x in signals]).ravel())
    return np.asarray(result,np.float32).reshape(-1,15)


def geometry_pair(images, shapes):
    link=[np.zeros(len(p),np.float32) for p in shapes]
    for i,j,q in pair_indices(*shapes):
        link[0][i]=q;link[1][j]=q
    result=[]
    area=[vision.areas(p) for p in shapes]
    typical=[np.percentile(a,65) if len(a) else 1 for a in area]
    for k,(im,polys) in enumerate(zip(images,shapes)):
        if not polys:
            result.append(np.empty((0,39),np.float32))
            continue
        _,edges=bounds(im,polys)
        center=np.array([p.mean(0) for p in polys])
        d2=np.sum((center[:,None,:]-center[None,:,:])**2,2)
        np.fill_diagonal(d2,np.inf)
        nb=np.argsort(d2,axis=1)[:,:min(5,max(1,len(polys)-1))]
        local=np.maximum(1,np.median(area[k][nb],axis=1))
        expected=typical[1-k]*((1/.44 if k==0 else .44)**2)
        ratio=np.c_[area[k]/typical[k],area[k]/local,area[k]/max(1,expected),
                    link[k],np.full(len(polys),np.median(link[k])),
                    np.full(len(polys),np.log1p(len(polys))),
                    np.sqrt(np.minimum(d2.min(1),3*typical[k])/typical[k]),
                    center[:,0]/im.width,center[:,1]/im.height]
        result.append(np.column_stack([edges,border_evidence(im,polys),ratio]).astype(np.float32))
    return result


def extract(args):
    root,cache,folder,frame,split=args
    mod_folder='9_16_train_set/train' if split!='test' else '9_30_test_set/test'
    images=data.images(root/mod_folder,frame);polys=[]
    for mod in data.MODS:
        with np.load(folder/f'{frame}_{mod}.npz') as z:
            proposal=load_polys(z)
            if split=='fit' and len(proposal):
                # Sample a plausible module lattice using image-only proposals and
                # training annotations. No proposal depends on another flight's model.
                rng=np.random.default_rng(91+int(frame.split('_')[-1]))
                q=z['iou'];area=vision.areas(proposal)
                if q.shape[0]:
                    strong=np.unique(q.argmax(1));strong=strong[q[:,strong].max(0)>.55]
                    scale=np.median(area[strong]) if len(strong) else max(1,np.median(area))
                    weak=np.flatnonzero((q.max(0)<.55)&(area>.2*scale)&(area<2.8*scale))
                    ids=np.r_[strong,rng.choice(weak,min(len(weak),len(strong)//3+2),replace=False)]
                    proposal=improve(images[len(polys)],[proposal[i] for i in ids])
            polys.append(proposal)
    features=geometry_pair(images,polys)
    for mod,p,x in zip(data.MODS,polys,features):
        obj={'x':x}
        if split=='fit':
            with np.load(cache/'gt'/f'{frame}_{mod}.npz') as z:truth=load_polys(z)
            iou=vision.overlap(truth,p)[1] if truth and p else np.zeros((len(truth),len(p)))
            obj['iou']=iou.max(0,initial=0)
        np.savez(cache/f'outline_{split}'/f'{frame}_{mod}.npz',**obj)


def prepare(root,cache,folder,frames,split,workers):
    out=cache/f'outline_{split}';out.mkdir(exist_ok=True,parents=True)
    tasks=[(root,cache,folder,f,split) for f in frames if not all((out/f'{f}_{m}.npz').exists() for m in data.MODS)]
    for _ in data.parallel(extract,tasks,workers):pass


def train(cache, frames, out):
    for mod in data.MODS:
        rows=[];targets=[]
        for f in frames:
            with np.load(cache/'outline_fit'/f'{f}_{mod}.npz') as z:
                x,y=z['x'],z['iou'];use=(y<.48)|(y>.63)
                rows.append(x[use]);targets.append(y[use]<.48)
        samples=np.vstack(rows);target=np.concatenate(targets)
        # Fit the probability that the box is unreliable. Balance by downsampling true modules.
        forest=Forest.fit(samples,target,1803,3,52)
        save([forest],out/f'outline_{mod}.npz')
