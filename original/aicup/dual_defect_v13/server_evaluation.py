"""Score real detector boxes with the held-out VLM, then compare at a matched prediction count."""
from pathlib import Path
from functools import lru_cache
from collections import Counter, defaultdict
import json
import gzip
import numpy as np
from scipy.special import logit
from policy import thermal_links, revise

@lru_cache(maxsize=1)
def image_pairs():
    with gzip.open(Path(__file__).resolve().parent/'assets/registered_ir.json.gz','rt') as stream:
        return [(a,b,m,np.array(x),np.array(y)) for a,b,m,x,y in json.load(stream)]

def evaluate(records,vlm,expert,truth):
    import common
    import review
    import metric
    groups=common.groups()
    rows=[]
    base=[]
    for f,record in records.items():
        probs=np.asarray(record['raw'])
        polys=record['polys']
        votes=review.align(polys,expert[f])
        for i in np.argsort(-probs)[:15]:
            if probs[i]<.01:
                continue
            key=f'{f}_{i}.jpg'
            score=logit(np.clip(min(probs[i],vlm[key]),1e-5,1-1e-5))
            if np.isfinite(votes[i]):
                score+=np.clip(logit(np.clip(votes[i],1e-5,1-1e-5)),0,3)
            base.append(score)
            rows.append(dict(frame=f,k=int(i),poly=polys[i]))
    pairs=(p for p in image_pairs() if p[0] in records and p[1] in records and groups[p[0]]==groups[p[1]])
    links=thermal_links(rows,pairs)
    scores=np.asarray(base)
    target={f:truth[f] for f in records}
    budget=sum(map(len,target.values()))
    operating_points=json.loads((Path(__file__).resolve().parent/'deployment.json').read_bytes())
    out={}
    for name,values in [('v12',scores),('v13',revise(rows,scores,links))]:
        for mode in ['matched_count','submission_cutoff']:
            counts=Counter()
            pred=defaultdict(list)
            total=0
            for i in np.argsort(-values,kind='stable'):
                if mode=='matched_count' and total>=budget:
                    break
                if mode=='submission_cutoff' and values[i]<operating_points[name]:
                    break
                r=rows[i]
                f=r['frame']
                if counts[f]<8:
                    pred[f].append(dict(label='hotspot',points=r['poly']))
                    counts[f]+=1
                    total+=1
            result=metric.score(target,pred)
            n,k,*_=result['sums']['hotspot']
            hits=len(result['matches'])
            out[name+'_'+mode]=dict(frames=len(records),GT=n,TP=hits,FP=k-hits,FN=n-hits,TIoU=result['classes'].get('hotspot'))
    return out
