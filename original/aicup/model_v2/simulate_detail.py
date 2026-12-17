import json
import numpy as np
from PIL import Image
from common import data,vision
from dataset import load_polys
import detail, patches


def gen_job(args):
    root,cache,f=args
    folder=cache/'synthetic'; name=f+'_EO.npz'
    rng=np.random.default_rng(int(f.split('_')[-1])+8941)
    with np.load(cache/'gt'/name) as z:
        gt=load_polys(z);y=z['label']
    neg=np.flatnonzero(y==0);tiles=[];labels=[]
    if len(neg):
        with Image.open(root/'9_16_train_set/train/EO/image'/(f+'.jpg')) as src:im=src.convert('RGB')
        yy,xx=np.mgrid[:detail.H,:detail.W]
        for kind in (0,0,1,1,1,2,3):
            p=patches.quad(gt[rng.choice(neg)]);center=p.mean(0);p=center+.945*(p-center)
            c=np.asarray(im.transform((detail.W,detail.H),Image.Transform.QUAD,tuple(p[[0,3,2,1]].ravel()),Image.Resampling.BILINEAR))
            if kind:c=patches.simulate(c,"EO",kind,rng)
            else:
                # Realistic nuisance negatives: a smooth sun reflection or a broad shadow.
                x0,y0=rng.uniform(0,detail.W),rng.uniform(0,detail.H)
                glow=np.exp(-((xx-x0)/rng.uniform(12,65))**2-((yy-y0)/rng.uniform(12,80))**2)
                c=np.clip(c+rng.uniform(-100,180)*glow[...,None],0,255).astype(np.uint8)
            tiles.append(np.asarray(Image.fromarray(c).convert('L')));labels.append(kind)
    d=detail.encode_tiles(tiles)
    np.savez(folder/name,d=d,y=np.asarray(labels,int))
    return f


def prepare(root,cache,frames,workers):
    detail.build(); (cache/'synthetic').mkdir(exist_ok=True)
    tasks=[(root,cache,f) for f in frames if not (cache/'synthetic'/(f+'_EO.npz')).exists()]
    for _ in data.parallel(gen_job,tasks,workers):pass
