"""Fit the existing panel-interior crack verifier and score the unseen-site EO shortlist."""
from pathlib import Path
import sys
import pickle
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
import torch
import numpy as np
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'crack_verifier'))
from images import Features, make_crops
from verifier import predict_with_support, fit_predict

def save(split, scores):
    ids=list(scores)
    np.savez_compressed(HERE/(split+'_appearance.npz'),frame=[f for f,k in ids],k=[k for f,k in ids],
                        logits=[scores[key] for key in ids])

def main():
    scores,_=predict_with_support('train',paired_folds=True)
    save('train',scores)
    polygons={r['frame']:r['EO']['polys'] for r in pickle.load(open(ROOT/'model_v3/output/cache_test.pkl','rb')) if r['ir_color']}
    by=defaultdict(list)
    for m in map(json.loads,open(ROOT/'model_v3/vlm_pack/meta.jsonl')):
        if m['split']=='test' and m['mod']=='EO' and m['frame'] in polygons:
            f,k=m['frame'],m['k']
            by[f].append(dict(k=k,poly=polygons[f][k]))
    entries=[('test',dict(frame=f,rows=rs),False) for f,rs in sorted(by.items())]
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    net=Features('cpu')
    ids,features=[],[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i in range(0,len(entries),4):
            crops=[]
            for part in pool.map(make_crops,entries[i:i+4]):
                for (f,k,g,y),c in part:
                    ids.append((f,k))
                    crops.append(c)
            if crops:
                features.append(net.extract(crops))
    ev=dict(frame=np.array([f for f,k in ids]),group=np.array(['test']*len(ids)),X=np.concatenate(features))
    with np.load(ROOT/'crack_verifier/labels_features.npz') as data, threadpool_limits(limits=2):
        _,prob=fit_predict(data,ev,None)
    save('test',dict(zip(ids,prob)))

if __name__=='__main__':
    main()
