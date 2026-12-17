"""Compare one change at a time with V12, using identical budgets and original polygons."""
from pathlib import Path
import sys
from collections import defaultdict
import json
import zipfile
import gzip
import hashlib

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT/'dual_defect_v12'), str(ROOT/'hotspot_consensus'), str(ROOT/'hotspot_review')]
import run as old
import review
import boundary
from register_ir import register
from policy import thermal_links, revise
from study import dataset, ranked, common, combine, MODEL
import metric


def zipped(name):
    with zipfile.ZipFile(ROOT/'hotspot_v11_gpu_check.zip') as archive:
        with archive.open('hotspot_v11_gpu_check/assets/'+name+'.json.gz') as stream:
            return json.loads(gzip.decompress(stream.read()))


def read(path):
    with gzip.open(path,'rt') as stream:
        return json.load(stream)


def geometry(mod, rows, selected, split):
    groups = defaultdict(list)
    for i in selected:
        groups[rows[i]['frame']].append(i)
    out = {}
    for f, ids in groups.items():
        img = cv2.imread(common.image_path(split, mod, f), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f)
        for i in ids:
            p = rows[i]['poly']
            # Boundary refitting is valid only for convex four-sided proposals.
            if len(p)!=4 or not cv2.isContourConvex(np.float32(p)):
                continue
            q = boundary.refine(img, p, inset=.5)
            a,b = metric.to_polygon(p), metric.to_polygon(q)
            if b is not None and a.intersection(b).area/a.union(b).area >= .9:
                out[i] = q
    return out


def select(mod, rows, scores, budget):
    return ranked(rows,scores,np.ones(len(rows), bool),budget,old.NEW_CAP[mod])


def measure(mod, rows, ids, truth, refined):
    label = old.LABEL[mod]
    pred = defaultdict(list)
    for i in ids:
        r=rows[i]
        pred[r['frame']].append(dict(points=refined.get(i,r['poly']),label=label))
    scores = metric.score(truth,pred)
    hits=len(scores['matches'])
    n,k,*_=scores['sums'][label]
    return dict(gt=n, TP=hits, FP=k-hits, FN=n-hits, TIoU=round(scores['classes'][label],6))


def train_ir():
    # The archived fold-A detector generated polygons from the images. No VLM logits
    # on those predicted polygons are available locally. Replay the detector branch.
    raw=zipped('foldA')
    experts=zipped('expert_train')
    rows=[]
    scores=[]
    for f, record in raw.items():
        p=np.asarray(record['raw'])
        polys=record['polys']
        v=review.align(polys,experts[f])
        for k in np.argsort(-p)[:15]:
            if p[k]<.01:
                continue
            rows.append(dict(frame=f,k=int(k),poly=polys[k]))
            score=combine.lg(p[k])+np.clip(combine.lg(v[k]),0,3) if np.isfinite(v[k]) else combine.lg(p[k])
            scores.append(score)
    return rows,np.asarray(scores),list(raw)


def train_eo(votes):
    frames=read(ROOT/'crack_gpu_results/scores.json.gz')['predicted_fused']['frames']
    rows=[dict(r,frame=f['frame'],id=f"proposal_{f['frame']}_{r['k']}") for f in frames for r in f['rows']]
    base=np.array([.5*(combine.lg(r['cnn'])+combine.lg(r['vlm'])) for r in rows])
    return rows,old.adjusted('EO',rows,base,votes),[f['frame'] for f in frames]


def registrations(split, recs):
    if split=='train':
        return [(a,b,m,np.asarray(x),np.asarray(y)) for a,b,m,x,y in zipped('registered_ir')]
    return register('test',recs,MODEL/'output/scene_embed.npz')


def evaluate(mod, rows, scores, links, frames):
    truth={f:[s for s in common.load_shapes(mod,f) if s['label']==old.LABEL[mod]] for f in frames}
    groups=common.groups()
    # Different flight groups are never permitted to supply evidence to one another here.
    links=[e for e in links if groups[e[0]]==groups[e[2]]]
    results={}
    subsets={'all':set(frames),'half_density':{f for f in frames if hashlib.sha256(f.encode()).digest()[0]%2==0}}
    for tag,subset in subsets.items():
        gt={f:truth[f] for f in sorted(subset)}
        local=[i for i,r in enumerate(rows) if r['frame'] in subset]
        rs=[rows[i] for i in local]
        base=scores[local]
        updated=revise(rs,base,links)
        budget=sum(map(len,gt.values()))
        prev=select(mod,rs,base,budget)
        next_ids=select(mod,rs,updated,budget)
        outlines=geometry(mod,rs,next_ids,'train')
        results[tag]={'single':measure(mod,rs,prev,gt,{}),'views':measure(mod,rs,next_ids,gt,{}),
                      'views_edges':measure(mod,rs,next_ids,gt,outlines)}
    return results


def main():
    votes=read(ROOT/'dual_defect_v12/aligned_votes.json.gz')
    data,recs=dataset()
    report={}
    for mod in ['EO','IR']:
        rows,scores,frames=train_eo(votes) if mod=='EO' else train_ir()
        if mod=='EO':
            links=read(ROOT/'crack_precision/train_links.json.gz')
        else:
            links=thermal_links(rows,registrations('train',None))
        report[mod]={'predicted_polygons':evaluate(mod,rows,scores,links,frames)}
        print(mod,report[mod],flush=True)
        if mod=='IR':
            # Check the actual V12 fusion including held-out VLM on annotated crops too.
            rs,X=data[mod,'train']
            shape={f:common.load_shapes('IR',f) for f in {r['frame'] for r in rs}}
            rs=[dict(r,poly=shape[r['frame']][r['k']]['points']) for r in rs]
            g=common.groups()
            links=thermal_links(rs,[z for z in registrations('train',None) if g[z[0]]==g[z[1]]])
            base=old.adjusted(mod,rs,X[:,0],votes)
            new=revise(rs,base,links)
            y=np.array([r['label'] for r in rs])
            from study import metrics
            report[mod]['annotated']={scope:{name:metrics(rs,y,sc,mask,8) for name,sc in [('v12',base),('views',new)]}
                                       for scope,mask in [('all',y>=0),('pseudocolor',np.array([r['recolor'] for r in rs]))]}
            print(report[mod]['annotated'],flush=True)
    (HERE/'validation.json').write_text(json.dumps(report,indent=2))
    return report

if __name__=='__main__':
    main()
