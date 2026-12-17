"""Development implementation of the published polygon score (native intersections)."""
import ctypes as ct
import json
import numpy as np
import os
import subprocess
from collections import Counter,defaultdict
from pathlib import Path
from common import HERE,ROOT,vision
import patches
from predict2 import REASONS

penalty_fn=None

def get_penalty():
    global penalty_fn
    if penalty_fn is None:
        lib=HERE/".build"/("penalty"+vision.LIB.suffix)
        src=HERE/"penalty.cpp"
        if not lib.exists() or lib.stat().st_mtime<src.stat().st_mtime:
            lib.parent.mkdir(parents=True,exist_ok=True)
            subprocess.run([os.environ.get("CXX","c++"),"-O3","-std=c++17","-fPIC","-shared",str(src),"-o",str(lib)],check=True)
        penalty_fn=ct.CDLL(str(lib)).other_area
        penalty_fn.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int]
        penalty_fn.restype=ct.c_double
    return penalty_fn

def other(polys):
 coords=np.ascontiguousarray(np.concatenate(polys),np.float64)
 lengths=np.array([len(x) for x in polys],np.int32)
 return get_penalty()(coords.ctypes.data,lengths.ctypes.data,len(polys))
def stats(gt,pred):
 n,m=len(gt),len(pred)
 if not n or not m:return np.array([n,m,0,0]), []
 ag,ap=vision.areas(gt),vision.areas(pred)
 inter,iou=vision.overlap(gt,pred)
 ids=np.arange(n); j=inter.argmax(1)
 r=(iou[ids,j]*inter[ids,j]/np.maximum(1e-9,ag)).sum(dtype=np.float64)
 ps=inter.argmax(0); best=np.zeros(n)
 for j,i in enumerate(ps):
  if inter[i,j]<=0:continue
  overlaps=np.flatnonzero(inter[:,j]>0)
  excess=other([pred[j],gt[i],*[gt[k] for k in overlaps if k!=i]]) if len(overlaps)>1 else 0.
  s=iou[i,j]*(1.-min(1.,excess/max(1e-9,ap[j])))
  best[i]=max(best[i],s)
 gidx,pidx=np.nonzero(iou>=.5);seen_g=set();seen_p=set();matched=[]
 for idx in np.argsort(-iou[gidx,pidx],kind='stable'):
  g,j=gidx[idx],pidx[idx]
  if g not in seen_g and j not in seen_p:
   seen_g.add(g);seen_p.add(j);matched.append((g,j))
 return np.array([n,m,r,best.sum()]),matched

def score(totals):
    scores = {}
    for label, (n_gt, n_predictions, recall_sum, precision_sum) in totals.items():
        if n_gt == 0 and n_predictions == 0:
            continue
        recall = recall_sum / max(n_gt, 1)
        precision = precision_sum / max(n_predictions, 1)
        scores[label] = 2 * precision * recall / (precision + recall) if precision + recall else 0.
    return scores, float(np.mean(list(scores.values()))) if scores else 0.


def box(a, b, c, d):
    return np.array([[a, b], [c, b], [c, d], [a, d]], np.float32)


def polygon(points):
    coords = np.asarray(points, np.float32)
    if len(coords) == 2:
        x0, y0 = coords.min(0)
        x1, y1 = coords.max(0)
        return box(x0, y0, x1, y1)
    return coords


def evaluate(answers,root=ROOT):
    totals=defaultdict(lambda:np.zeros(4))
    family=defaultdict(Counter)
    for key,objects in answers.items():
        mod,frame=key.split("/")
        anno=json.loads((root/"9_16_train_set/train"/mod/"label"/(frame+".json")).read_bytes())["shapes"]
        for cls in ("solar_panel","crack" if mod=="EO" else "hotspot"):
            truth=[s for s in anno if s["label"]==cls];pred=[s for s in objects if s["label"]==cls]
            vals,pairs=stats([polygon(s["points"]) for s in truth],
                             [polygon(s["points"]) for s in pred])
            totals[cls]+=vals
            if cls=="solar_panel":continue
            types=[patches.reason_family(mod,cls,s.get("reason") or "") for s in truth]
            for typ in types:family[f"{mod}_{typ}"]["gt"]+=1
            for g,j in pairs:
                t=family[f"{mod}_{types[g]}"];t["matched"]+=1
                text=pred[j].get("reason","")
                typ=REASONS[mod].index(text)+1 if text in REASONS[mod] else patches.reason_family(mod,cls,text)
                t["same_family"]+=int(typ==types[g])
    cls,tiou=score(totals)
    return {"F1_TIoU":tiou,"classes":cls,"total_if_text_zero":.7*tiou,"total_if_text_one":.7*tiou+.3,
            "family":dict(family),"sums":{k:v.tolist() for k,v in totals.items()}}
