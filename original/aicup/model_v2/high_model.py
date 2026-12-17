"""High-resolution real/simulated defect votes and in-frame hard-negative learning."""
import numpy as np
from common import Forest
from learning import patch_input,summary,pool,peer_reference
from detail import relative


def panel_features(m,d,rm,rd):
    return np.column_stack([summary(patch_input(m,rm)),relative(d,rd)]).astype(np.float32)


def fit_physical(cache,groups,frames,mod):
    rng=np.random.default_rng(601); blocks=[];labels=[];flights=[]
    for f in frames:
        name=f'{f}_{mod}.npz'
        with np.load(cache/'gt'/name) as base,np.load(cache/'detail_train'/name) as extra:
            gt=base['maps'];y=base['label'];dd=extra['gt']
            if not len(y):continue
            rm,rd=peer_reference(gt),dd
            neg=np.flatnonzero(y==0); idx=np.r_[np.flatnonzero(y>0),rng.choice(neg,min(14,len(neg)),replace=False)]
            for m,d,l in ((gt[idx],dd[idx],y[idx]),(extra['hm'],extra['hard'],extra['hl'])):
                if len(l):
                    blocks.append(panel_features(m,d,rm,rd));labels.extend(l);flights.extend([groups[f]]*len(l))
    x=np.vstack(blocks);y=np.array(labels);g=np.array(flights)
    ids=[]
    for gr in np.unique(g):
        pos=np.flatnonzero((g==gr)&(y>0))
        if len(pos):ids.extend(rng.choice(pos,min(700,max(180,len(pos)*2)),replace=True))
    rows=np.r_[np.array(ids,int),np.flatnonzero(y==0)]
    forests=[]
    for k,cols in enumerate(columns(x.shape[1])):
        forests.append(Forest.fit(x[rows][:,cols],y[rows]>0,623+k,8,40))
    return forests


def columns(n):
    # Last 396 columns hold absolute, signed and unsigned peer-relative high-res features.
    return [np.arange(n),np.arange(n-264,n),np.arange(n-396,n-264)]


def prob_physical(fs,m,d):
    if not len(m):return np.empty((0,3))
    x=panel_features(m,d,peer_reference(m),d)
    return np.column_stack([f.predict(x[:,cols]) for f,cols in zip(fs,columns(x.shape[1]))])


def save(fs,path):
    np.savez_compressed(path,**{f'{j}_{i:03d}':a for j,f in enumerate(fs) for i,a in enumerate(f.trees)})


def load(path,count=3):
    with np.load(path,allow_pickle=False) as z:
        return [Forest([z[k] for k in sorted(z.files) if k.startswith(str(j)+'_')]) for j in range(count)]


def task(args):
    cache,groups,frames,mod,out=args
    fs=fit_physical(cache,groups,frames,mod)
    if mod=="EO":save([fit_spots(cache,groups,frames,mod)],out/"spots.npz")
    save(fs,out/f'{mod}_detail.npz')
    return mod


def spot_columns():
    # Sizes of compact bright regions and their excess over other grid intersections.
    select=np.r_[np.arange(0,70),np.arange(98,105),np.arange(126,130)]
    return np.r_[select,132+select]


def fit_spots(cache,groups,frames,mod):
    rng=np.random.default_rng(974);xs=[];ys=[];real=[]
    for f in frames:
        name=f'{f}_{mod}.npz'
        with np.load(cache/'gt'/name) as z,np.load(cache/'detail_train'/name) as extra,np.load(cache/'synthetic'/name) as synth:
            lab=z['label'];d=extra['gt']
            if not len(lab):continue
            neg=np.flatnonzero(lab!=1)
            idx=np.r_[np.flatnonzero(lab==1),rng.choice(neg,min(20,len(neg)),replace=False)]
            for sample,typ,artificial in ((d[idx],lab[idx],False),(extra['hard'],extra['hl'],False),
                                         (synth['d'],synth['y'],True)):
                if not len(sample):continue
                xs.append(relative(sample,d)[:,spot_columns()])
                ys.extend(typ==1);real.extend([not artificial]*len(typ))
    y=np.array(ys);x=np.vstack(xs);real=np.array(real)
    sel0=np.flatnonzero(~y); a=np.flatnonzero(y&real);b=np.flatnonzero(y&~real)
    ids=np.r_[sel0,rng.choice(b,min(1250,len(b)),replace=False),
              rng.choice(a,900,replace=True) if len(a) else np.array([],int)]
    return Forest.fit(x[ids],y[ids],1083,10,40)
