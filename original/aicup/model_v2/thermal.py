"""Learn infrared hotspot morphology after suppressing illumination gradients."""
import numpy as np
from common import Forest
from high_model import save


def descriptors(temps):
    if not len(temps):return np.empty((0,132),np.float32)
    t=temps.astype(np.float32)
    median=np.median(t,(1,2),keepdims=True)
    t=np.where(t<.035,median,t)
    h,w=t.shape[1:]
    u,v=np.meshgrid(np.arange(w,dtype='f')-(w-1)/2,np.arange(h,dtype='f')-(h-1)/2)
    gx=np.median(np.diff(t,axis=2),(1,2));gy=np.median(np.diff(t,axis=1),(1,2))
    corrected=t-gx[:,None,None]*u-gy[:,None,None]*v
    flat=t-np.median(t,1,keepdims=True)-np.median(t,2,keepdims=True)+median
    cols=[]
    for grid in (t,corrected,flat):
        center=np.median(grid,(1,2),keepdims=True)
        diff=grid-center
        d=diff.reshape(len(t),-1)
        percent=np.quantile(d,[.02,.10,.25,.75,.85,.90,.95,.98,1],axis=1).T
        scale=np.maximum(.008,percent[:,-1])
        cols.extend([percent,percent/scale[:,None]])
        dx=np.diff(diff,axis=2);dy=np.diff(diff,axis=1)
        for part in (dx,dy):
            arr=abs(part.reshape(len(t),-1))
            q=np.quantile(arr,[.5,.85,.95,1],axis=1).T
            cols.extend([q,q/scale[:,None]])
        for frac in (.35,.65):
            hot=diff>np.maximum(.022,scale*frac)[:,None,None]
            area=hot.sum((1,2)).clip(1)
            nx=hot.sum(2).max(1);ny=hot.sum(1).max(1)
            edges=np.count_nonzero(np.diff(hot,axis=1),(1,2))+np.count_nonzero(np.diff(hot,axis=2),(1,2))
            cols.extend([hot.mean((1,2))[:,None],(nx*ny/area)[:,None],(edges/np.sqrt(area))[:,None],
                         (nx/w)[:,None],(ny/h)[:,None]])
    return np.column_stack(cols).astype(np.float32)


def learn(cache,frames,out):
    rng=np.random.default_rng(1332);arrays=[];classes=[];sources=[]
    def collect(x,y,source):
        if len(x):
            arrays.append(x);classes.extend(y);sources.extend([source]*len(y))
    for f in frames:
        name=f'{f}_IR.npz'
        with np.load(cache/'gt'/name) as z,np.load(cache/'detail_train'/name) as hard:
            t=z['maps'][...,0].astype('f');y=z['label'];neg=np.flatnonzero(y==0)
            chosen=np.r_[np.flatnonzero(y),rng.choice(neg,min(12,len(neg)),replace=False)]
            collect(t[chosen],y[chosen],0)
            collect(hard['hm'][...,0].astype('f'),hard['hl'],0)
            collect(z['sm'][...,0].astype('f'),z['sl'],1)
            n=min(len(neg),4)
            if n:
                chips=t[rng.choice(neg,n,replace=False)].copy()
                u,v=np.meshgrid(np.linspace(-1,1,8),np.linspace(-1,1,12))
                for chip in chips:
                    cx,cy=rng.uniform(-1.2,1.2,2);sx,sy=rng.uniform(.25,1.4,2)
                    light=np.exp(-((u-cx)/sx)**2-((v-cy)/sy)**2)
                    chip[:]=np.clip(chip+rng.uniform(-.24,.27)*light+rng.uniform(-.12,.12)*u+rng.uniform(-.12,.12)*v,0,1)
                collect(chips,np.zeros(n,int),1)
    tiles=np.concatenate(arrays);x=np.concatenate([descriptors(tiles[i:i+512]) for i in range(0,len(tiles),512)])
    y=np.array(classes);src=np.array(sources);training=[]
    negatives=np.flatnonzero(y==0)
    for j in range(2):
        rows=[negatives]
        for kind in (1,2,3):
            artificial=np.flatnonzero((src==1)&(y==kind))
            rows.append(rng.choice(artificial,min(len(artificial),700+350*j),replace=False))
            real=np.flatnonzero((src==0)&(y==kind))
            if len(real):
                rows.append(rng.choice(real,1100 if j==0 else 260,replace=True))
        use=np.concatenate(rows)
        training.append(Forest.fit(x[use],y[use]>0,1348+j,5,42))
    save(training,out/'thermal.npz')


def predict(trees,maps):
    if not len(maps):return np.zeros(0,np.float32)
    x=descriptors(maps[...,0])
    return .58*trees[0].predict(x)+.42*trees[1].predict(x)
