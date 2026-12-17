"""Grow adjacent module hypotheses from a detected grid, then measure edge support."""
import numpy as np
from common import vision
from patches import quad


def oriented(p):
    return p if np.sum(p[:,0]*np.roll(p[:,1],-1)-p[:,1]*np.roll(p[:,0],-1))>=0 else p[::-1].copy()


def crop_to_frame(poly,w,h):
    a=poly.tolist()
    for axis,limit,sign in [(0,0,1),(1,0,1),(0,w-1,-1),(1,h-1,-1)]:
        if not a:break
        res=[];last=np.array(a[-1]);d0=(last[axis]-limit)*sign
        for point in a:
            cur=np.asarray(point);d=(cur[axis]-limit)*sign
            if (d>=0)!=(d0>=0):res.append((last+(cur-last)*(d0/(d0-d))).tolist())
            if d>=0:res.append(point)
            last,d0=cur,d
        a=res
    return np.asarray(a,np.float32)


def propose(image,seeds):
    seeds=[oriented(np.asarray(p,np.float32)) for p in seeds]
    if not seeds:return [],0
    w,h=image.size;area=vision.areas(seeds)
    full=[i for i,p in enumerate(seeds) if len(p)==4 and np.all(p.min(0)>2)
          and np.all(p.max(0)<[w-3,h-3]) and area[i]>25]
    if not full:return seeds,len(seeds)
    typical=np.percentile(area[full],60)
    reliable=[i for i in full if .63*typical<area[i]<1.55*typical]
    gray=np.asarray(image.convert("L")); scale=max(2,np.sqrt(typical)*.18)
    extra={};existing={tuple(np.round(p.mean(0)/scale).astype(int)) for i,p in enumerate(seeds) if area[i]>.50*typical}
    for i in reliable:
        q=quad(seeds[i]);u=(q[1]+q[2]-q[0]-q[3])/2;v=(q[2]+q[3]-q[0]-q[1])/2
        if abs(np.dot(u,v))>.42*np.linalg.norm(u)*np.linalg.norm(v):continue
        for dx,dy in ((-1,0),(1,0),(0,1),(0,-1),(-1,-1),(-1,1),(1,-1),(1,1),(2,0),(-2,0),(0,2),(0,-2)):
            new=q+1.017*(dx*u+dy*v)
            center=new.mean(0); key=tuple(np.round(center/scale).astype(int))
            if key in existing:continue
            if key in extra:
                extra[key][1]+=1; continue
            if (new.max(0)<0).any() or (new.min(0)>[w-1,h-1]).any():continue
            if (new.min(0)<0).any() or (new.max(0)>[w-1,h-1]).any():new=crop_to_frame(new,w,h)
            if len(new)<3 or vision.areas([new])[0]<.28*typical:continue
            center=new.mean(0)
            points=np.vstack([center,(new+center)/2]).round().astype(int)
            if (gray[points[:,1].clip(0,h-1),points[:,0].clip(0,w-1)]>13).mean()<.75:continue
            extra[key]=[oriented(new),1]
    ordered=sorted(extra.values(),key=lambda t:-t[1])
    return seeds+[p for p,_ in ordered[:400]],len(seeds)


def bounds(image,polys):
    if not polys:return [],np.empty((0,15),np.float32)
    y=np.asarray(image.convert("L"),dtype=np.float32);h,w=y.shape
    centers=np.array([p.mean(0) for p in polys]);areas=vision.areas(polys)
    offsets=np.arange(-6,7,dtype=np.float32)
    starts=[];ends=[];parent=[]
    for i,p in enumerate(polys):
        for a,b in zip(p,np.roll(p,-1,axis=0)):starts.append(a);ends.append(b);parent.append(i)
    a,b,idx=np.asarray(starts),np.asarray(ends),np.asarray(parent);vel=b-a
    unit=vel/np.maximum(np.linalg.norm(vel,axis=1)[:,None],.001)
    normal=np.stack([-unit[:,1],unit[:,0]],axis=1)
    t=np.linspace(.10,.90,28,dtype=np.float32)
    xy=a[:,None,:]+vel[:,None,:]*t[None,:,None]
    # The offset search radius scales with the apparent size of the module.
    step=np.clip(np.sqrt(areas[idx])*.009,.3,1.65)
    def sample(add):
        shift=step[:,None]*(offsets[None,:]+add)
        loc=(xy[:,None,:,:]+normal[:,None,None,:]*shift[:,:,None,None]).round().astype(int)
        return y[loc[...,1].clip(0,h-1),loc[...,0].clip(0,w-1)]
    middle=sample(0); left=sample(-2.2);right=sample(2.2)
    contrast=np.maximum(abs(middle-(left+right)/2),.65*abs(left-right))
    score=.7*np.mean(np.minimum(contrast,68),axis=2)+.3*np.quantile(contrast,.25,axis=2)
    best=np.argmax(score-abs(offsets)[None,:]*.60,axis=1)
    line=normal*(step*offsets[best])[:,None]
    strongest=score[np.arange(len(score)),best]
    at=0;out=[];features=[]
    for i,p in enumerate(polys):
        n=len(p); s=slice(at,at+n)
        # Intersect adjacent shifted supporting lines. Keep image boundaries fixed.
        aa=a[s]+line[s]; nn=normal[s]; offset=(aa*nn).sum(1)
        prev=np.roll(nn,1,axis=0); oo=np.roll(offset,1);det=prev[:,0]*nn[:,1]-prev[:,1]*nn[:,0]
        if np.min(np.abs(det))>.13:
            pts=np.stack([(oo*nn[:,1]-prev[:,1]*offset)/det,
                          (prev[:,0]*offset-oo*nn[:,0])/det],axis=1)
            pts=np.where((p<[1.5,1.5])|(p>[w-2.5,h-2.5]),p,pts)
            q=np.clip(pts,[0,0],[w-1,h-1]).astype(np.float32)
            if np.any(np.linalg.norm(q-p,axis=1)>np.sqrt(areas[i])*.15+2):q=p
        else:q=p
        q=oriented(q)
        out.append(q)
        edge=np.sort(strongest[s]);base=np.sort(score[s,6]);dx=np.ptp(p,axis=0); aspect=max(dx)/max(1,min(dx))
        features.append([edge[0],np.median(edge),edge[-1],edge.mean(),base[0],np.median(base),base[-1],
                         np.mean(np.abs(offsets[best[s]])),areas[i]/(w*h),aspect,areas[i]/max(1,np.prod(dx)),
                         n, min(dx)/min(w,h), np.min(p)<2, np.any(p.max(0)>[w-3,h-3])])
        at+=n
    return out,np.asarray(features,np.float32)


def improve(image,seeds):
    proposals,nseed=propose(image,seeds)
    if not proposals:return []
    reg,features=bounds(image,proposals)
    if len(reg)==nseed:return reg
    areas=vision.areas(reg);orig=np.arange(len(reg))<nseed
    support=features[:nseed,1];scale=max(2.,float(np.percentile(support,35)))
    selected=orig | ((features[:,1]>=max(4.,scale*.58)) & (features[:,0]>=1.2) & (features[:,9]<4.5))
    candidates=np.flatnonzero(selected)
    if len(candidates)<=1:return [reg[i] for i in candidates]
    _,iou=vision.overlap([reg[i] for i in candidates],[reg[i] for i in candidates])
    rank=orig[candidates]*100+np.minimum(features[candidates,1],80)
    keep=vision.nms(iou,np.argsort(-rank,kind="stable"),.38)
    return [reg[candidates[i]] for i in keep[:450]]
