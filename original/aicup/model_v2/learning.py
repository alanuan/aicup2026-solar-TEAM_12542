"""Few-shot panel classification with patch memory, a multiple-instance network and trees."""
import numpy as np
from common import Forest

CHANNELS=np.array([0,1,2,3,4,5,7,9,10,11,12,13,15,16,17,18,19])
LOCAL=np.array([1,2,3,4,6,7,8,9,10,11,12,13,15,16,17,18,19])
FLOOR=np.array([.035,.020,.020,.020,.012,.022,.006,.012,.012,.012,.011,.008,.009,.009,.12,.018,.018],np.float32)


def peer_reference(region):
    flat=region.astype(np.float32).reshape(len(region),-1,22)
    if not len(flat):
        return np.zeros(len(CHANNELS),np.float32),np.ones(len(CHANNELS),np.float32)
    vals=flat[:,:,CHANNELS].reshape(-1,len(CHANNELS))
    center=np.median(vals,axis=0)
    return center,np.maximum(1.4826*np.median(abs(vals-center),axis=0),FLOOR)


def patch_input(region,ref):
    m=region.astype(np.float32)
    center,scale=ref
    z=np.clip((m[...,CHANNELS]-center)/scale,-12,16)
    # Include stripe-shaped contrasts as well as point- and cell-sized responses.
    row=m[:,:,:,0].mean(2,keepdims=True);col=m[:,:,:,0].mean(1,keepdims=True)
    med=np.median(m[:,:,:,0],axis=(1,2),keepdims=True)
    stripe=np.stack([np.broadcast_to((row-med)/scale[0],m.shape[:3]),
                     np.broadcast_to((col-med)/scale[0],m.shape[:3])],axis=-1)
    return np.concatenate([m,z,stripe],axis=-1).reshape(len(m),96,-1).astype(np.float32)


def pool(m):
    if not len(m):return np.empty((0,m.shape[-1]*7),np.float32)
    ordered=np.sort(m,axis=1)
    return np.concatenate([m.mean(1),m.std(1), ordered[:,4],ordered[:,48],
                           ordered[:,-12:].mean(1),ordered[:,-4:].mean(1),ordered[:,-1]],axis=1)


def train_bank(normal,rng):
    x=normal.reshape(-1,normal.shape[-1])
    sel=rng.choice(len(x),min(22000,len(x)),replace=False)
    a=x[sel][:,LOCAL].astype(np.float32)
    mu=np.median(a,0);std=np.maximum(np.std(a,0),.01)
    a=np.clip((a-mu)/std,-6,6)
    centers=a[rng.choice(len(a),64,replace=False)].copy()
    for _ in range(8):
        distance=(a*a).sum(1)[:,None]+(centers*centers).sum(1)-2*a@centers.T
        group=distance.argmin(1)
        for i in range(len(centers)):
            if np.any(group==i):centers[i]=a[group==i].mean(0)
    return mu,std,centers


def with_memory(x,bank):
    mu,scale,c=bank
    sections=[]
    for start in range(0,len(x),96):
        a=x[start:start+96].astype(np.float32)
        z=np.clip((a[...,LOCAL]-mu)/scale,-9,9)
        flat=z.reshape(-1,z.shape[-1])
        dist=(flat*flat).sum(1)[:,None]+(c*c).sum(1)-2*flat@c.T
        err=np.sqrt(np.maximum(dist.min(1),0)/len(LOCAL)).reshape(*a.shape[:2],1)
        sections.append(np.concatenate([a,err],axis=2))
    return np.concatenate(sections) if sections else np.empty((0,96,x.shape[-1]+1),np.float32)


class PatchNet:
    """Shared patch MLP, max/mean pooling and a four-way module classifier."""
    def __init__(self,weights,mean,scale):
        self.w,self.mean,self.scale=weights,mean,scale

    def forward(self,x):
        x=np.clip((x.astype(np.float32)-self.mean)/self.scale,-7,9)
        w,b,u,c,v,d=self.w
        hidden=np.maximum(x@w+b,0)
        acts=np.maximum(hidden@u+c,0)
        pooled=np.concatenate([acts.max(1),acts.mean(1)],axis=1)
        logits=pooled@v+d
        ex=np.exp(logits-logits.max(1,keepdims=True))
        return ex/ex.sum(1,keepdims=True),(x,hidden,acts,pooled)

    @classmethod
    def fit(cls,x,labels,source,groups,seed):
        rng=np.random.default_rng(seed)
        # Sample negatives and real/synthetic positives independently per class and group.
        norm=rng.choice(np.flatnonzero(labels==0),min(1800,np.sum(labels==0)),replace=False)
        standard=x[norm].astype(np.float32).reshape(-1,x.shape[-1])
        mean=standard.mean(0);scale=np.maximum(standard.std(0),.012)
        widths=(x.shape[-1],40,24)
        w=[rng.normal(0,np.sqrt(2/widths[0]),(widths[0],40)).astype('f'),np.zeros(40,'f'),
           rng.normal(0,np.sqrt(2/40),(40,24)).astype('f'),np.zeros(24,'f'),
           rng.normal(0,.07,(48,4)).astype('f'),np.zeros(4,'f')]
        net=cls(w,mean,scale);m=[np.zeros_like(a) for a in w];s=[a.copy() for a in m]
        pools={}
        for label in range(4):
            for kind in (0,1):
                sel=np.flatnonzero((labels==label)&((source==2)==kind))
                pools[label,kind]=[sel[groups[sel]==g] for g in np.unique(groups[sel])]
        for step in range(1,421):
            indices=[]
            for label,n in enumerate([29,8,8,8]):
                for _ in range(n):
                    fake=int(label>0 and (rng.random()<.38 or not pools[label,0]))
                    options=pools[label,fake]
                    if options:indices.append(rng.choice(options[rng.integers(len(options))]))
            idx=np.array(indices)
            pr,(a,h,k,po)=net.forward(x[idx])
            grad=pr.copy();grad[np.arange(len(idx)),labels[idx]]-=1;grad/=len(idx)
            gv=po.T@grad;gd=grad.sum(0); gp=grad@w[4].T
            loc=k.argmax(1)
            gk=np.broadcast_to(gp[:,None,24:]/k.shape[1],k.shape).copy()
            gk[np.arange(len(idx))[:,None],loc,np.arange(24)[None,:]]+=gp[:,:24]
            gk*=k>0
            gu=h.reshape(-1,40).T@gk.reshape(-1,24);gc=gk.sum((0,1))
            gh=(gk@w[2].T)*(h>0)
            gw=a.reshape(-1,a.shape[-1]).T@gh.reshape(-1,40)
            grads=[gw,gh.sum((0,1)),gu,gc,gv,gd]
            lr=.0016*(.30+.70*(1+np.cos(np.pi*step/421))/2)
            for i,g in enumerate(grads):
                m[i]=.9*m[i]+.1*g;s[i]=.999*s[i]+.001*g*g
                w[i]-=lr*(m[i]/(1-.9**step))/(np.sqrt(s[i]/(1-.999**step))+1e-7)
        return net

    def predict(self,x):
        return np.concatenate([self.forward(x[i:i+96])[0] for i in range(0,len(x),96)])


def summary(x):
    # Pool raw and scene-relative patch evidence; add feature ranges for panel thirds.
    base=pool(x)
    lum=x[:,:,0].reshape(-1,12,8)
    row=lum.mean(2);col=lum.mean(1)
    s=np.column_stack([np.ptp(row,axis=1),np.ptp(col,axis=1),row.std(1),col.std(1),
                       np.max(np.abs(np.diff(row,axis=1)),axis=1),np.max(np.abs(np.diff(col,axis=1)),axis=1)])
    return np.column_stack([base,s]).astype(np.float32)


class Classifier:
    def __init__(self,bank,net,tree,peer):
        self.bank,self.net,self.tree,self.peer=bank,net,tree,peer

    @classmethod
    def fit(cls,x,y,source,groups,mod):
        rng=np.random.default_rng(1708)
        norm=np.flatnonzero((y==0)&(source==0))
        bank=train_bank(x[rng.choice(norm,min(1500,len(norm)),replace=False)],rng)
        x=with_memory(x,bank).astype(np.float16)
        net=PatchNet.fit(x,y,source,groups,449)
        feats=np.concatenate([summary(x[i:i+240].astype(np.float32)) for i in range(0,len(x),240)])
        # Each real defect phenotype contributes cases even when its source flight is short.
        rows=[]
        for label in range(1,4):
            for gr in np.unique(groups):
                ids=np.flatnonzero((y==label)&(source!=2)&(groups==gr))
                if len(ids):rows.extend(rng.choice(ids,min(500,max(110,len(ids))),replace=True))
            ids=np.flatnonzero((y==label)&(source==2))
            if len(ids):rows.extend(rng.choice(ids,min(230,len(ids)),replace=False))
        rows=np.r_[np.array(rows,int),np.flatnonzero(y==0)]
        tree=Forest.fit(feats[rows],y[rows]>0,602,7,42)
        dim=x.shape[-1]
        cols=np.r_[np.concatenate([np.arange(i*dim+22,(i+1)*dim) for i in range(7)]),np.arange(7*dim,feats.shape[1])]
        peer=Forest.fit(feats[rows][:,cols],y[rows]>0,931,6,36)
        return cls(bank,net,tree,peer)

    def predict(self,m):
        if not len(m):return np.empty((0,4))
        x=with_memory(patch_input(m,peer_reference(m)),self.bank)
        probs=self.net.predict(x)
        feats=summary(x)
        dim=x.shape[-1]
        cols=np.r_[np.concatenate([np.arange(i*dim+22,(i+1)*dim) for i in range(7)]),np.arange(7*dim,feats.shape[1])]
        t=self.tree.predict(feats);p=self.peer.predict(feats[:,cols])
        anom=.42*(1-probs[:,0])+.29*t+.29*p
        kind=probs[:,1:]/np.maximum(probs[:,1:].sum(1,keepdims=True),1e-10)
        return np.column_stack([1-anom,anom[:,None]*kind])

    def save(self,path):
        arrays=dict(mean=self.net.mean,scale=self.net.scale)
        for i,w in enumerate(self.net.w):arrays['w'+str(i)]=w
        for i,w in enumerate(self.bank):arrays['bank'+str(i)]=w
        for name,f in [('tree',self.tree),('peer',self.peer)]:
            for i,w in enumerate(f.trees):arrays[name+str(i).zfill(3)]=w
        np.savez_compressed(path,**arrays)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as z:
            net=PatchNet([z['w'+str(i)] for i in range(6)],z['mean'],z['scale'])
            bank=[z['bank'+str(i)] for i in range(3)]
            tree,peer=[Forest([z[k] for k in sorted(z.files) if k.startswith(key)]) for key in ('tree','peer')]
        return cls(bank,net,tree,peer)
