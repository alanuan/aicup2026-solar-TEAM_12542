"""Use directly registered views and tracks of the same IR module to review V10 calls."""
import cv2
import numpy as np
from collections import defaultdict
import common
import review
from evidence import Scene, apply, neighbors, overlap
from boundary import refine

def evidence(data,links,scenes):
    nbs=neighbors(links)
    outputs={}
    for f,(p,t,v,old) in data.items():
        z=[]
        for i in np.flatnonzero((t>.15)|(v>.40)|old):
            q=scenes[f].polys[i]
            if q is None:continue
            radius=max(35.,1.8*np.sqrt(cv2.contourArea(q)));cen=q.mean(0); peers=[]
            for other,mat,_,support in nbs[f]:
                if other not in scenes or np.count_nonzero(np.linalg.norm(support-cen,axis=1)<radius)<2:continue
                target=scenes[other];projected=apply(mat,q).astype(np.float32)
                if not target.visible(projected):continue
                j=target.match(projected)
                if j is not None:
                    _,pt,pv,pd=data[other];peers.append([pt[j],pv[j],pd[j]])
            z.append((i,peers))
        outputs[f]=z
    return outputs

def choose(data,ev):
    chosen={}
    for f,(poly,t,v,old) in data.items():
        mask=old.copy();strength=old.astype(float)
        for i,peers in ev[f]:
            if len(peers)<3:continue
            ar=np.array(peers);known=ar[np.isfinite(ar[:,1])]
            if len(known)<3:continue
            support=ar[:,2].mean();expert=np.median(known[:,1]);thermal=np.median(ar[:,0])
            if support>=.66 and expert>=.69 and (t[i]>=.5 or v[i]>=.69):
                mask[i]=True;strength[i]=1+support
            if support<=.34 and expert<.69:
                mask[i]=False
        if mask.sum()>3:mask=review.select(np.where(mask,strength,-1.),0)
        chosen[f]=mask
    return chosen

def components(data,links,scenes):
    keys={(f,i) for f,(p,t,v,old) in data.items() for i in np.flatnonzero((t>.15)|(v>.4)|old)}
    edges=[]
    for a,b,m,pa,pb in links:
        if a not in scenes or b not in scenes:continue
        for i in np.flatnonzero((data[a][1]>.15)|(data[a][2]>.4)|data[a][3]):
            q=scenes[a].polys[i]
            if q is None:continue
            radius=max(35.,1.8*np.sqrt(cv2.contourArea(q)))
            if np.count_nonzero(np.linalg.norm(pa-q.mean(0),axis=1)<radius)<2:continue
            q2=apply(m,q).astype(np.float32)
            j=scenes[b].match(q2)
            if j is None or (b,j) not in keys:continue
            io=overlap(q2,scenes[b].polys[j])
            if io>=.72:edges.append((float(io),(a,i),(b,j)))
    parent={k:k for k in keys};photos={k:{k[0]} for k in keys}
    def root(k):
        while parent[k]!=k:
            parent[k]=parent[parent[k]];k=parent[k]
        return k
    for _,a,b in sorted(edges,reverse=True):
        x,y=root(a),root(b)
        if x!=y and photos[x].isdisjoint(photos[y]):
            if len(photos[x])<len(photos[y]):x,y=y,x
            parent[y]=x;photos[x].update(photos.pop(y))
    groups=defaultdict(list)
    for k in sorted(keys):groups[root(k)].append(k)
    return list(groups.values())
def resolve(data,ev,groups):
    out=choose(data,ev)
    for group in groups:
        if len(group)<4:continue
        vs=np.array([data[f][2][i] for f,i in group]);ts=np.array([data[f][1][i] for f,i in group])
        ds=np.array([data[f][3][i] for f,i in group]);known=vs[np.isfinite(vs)]
        if len(known)<3:continue
        v=np.median(known); t=np.median(ts); frac=np.mean(ds)
        for f,i in group:
            if v>=.69 and t>=review.VLM_THRESHOLD and frac>=.5 and (data[f][1][i]>=.5 or data[f][2][i]>=.69):out[f][i]=True
            if v<.69 and np.mean(known<.69)>=.75 and not (data[f][2][i]>=.85):out[f][i]=False
    for f, mask in out.items():
        if mask.sum()>review.FRAME_CAP:
            _,thermal,expert,_=data[f]
            ranking=thermal+np.nan_to_num(expert,nan=0.)
            out[f]=review.select(np.where(mask,ranking,-np.inf),-1.)
    return out

def predict(data, links, split):
    scenes={}
    for f,(polys,_,_,_) in data.items():
        image=cv2.imread(common.image_path(split,'IR',f),cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f)
        scenes[f]=Scene([(p,0,0) for p in polys],image)
    direct=evidence(data,links,scenes)
    masks=resolve(data,direct,components(data,links,scenes))
    outlines={}
    for f,mask in masks.items():
        polygons=list(data[f][0])
        for k in np.flatnonzero(mask):
            updated=refine(scenes[f].img,polygons[k],inset=.5)
            # Preserve the candidate whenever an edge fit degenerates.
            a=review.metric.to_polygon(polygons[k]);b=review.metric.to_polygon(updated)
            if a is not None and b is not None and a.intersection(b).area/a.union(b).area>=.65:
                polygons[k]=updated
        outlines[f]=polygons
    return masks,outlines
