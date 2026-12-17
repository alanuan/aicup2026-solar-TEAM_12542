"""Register pairs of IR photos using image-wide correspondences on the IR images."""
from concurrent.futures import ThreadPoolExecutor
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT/'model_v3'))
import common


def describe(split, frame):
    gray = cv2.imread(common.image_path(split, 'IR', frame), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(frame)
    equal = cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(gray)
    keys, desc = cv2.SIFT_create(nfeatures=320, contrastThreshold=.025).detectAndCompute(equal,None)
    thumb=cv2.resize(gray,(40,32),interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    return np.float32([k.pt for k in keys]),desc,thumb


def pair_transform(pair, features):
    i,j = pair
    a,da,_ = features[i]
    b,db,_ = features[j]
    if min(len(a),len(b)) < 10:
        return None
    matcher = cv2.BFMatcher()
    def distinct(x,y):
        return {m.queryIdx:m.trainIdx for m,n in matcher.knnMatch(x,y,k=2) if m.distance < .76*n.distance}
    forward,back = distinct(da,db),distinct(db,da)
    matched=[(u,v) for u,v in forward.items() if back.get(v)==u]
    if len(matched)<10:
        return None
    u,v=np.asarray(matched).T
    transform,mask=cv2.estimateAffinePartial2D(a[u],b[v],method=cv2.RANSAC,ransacReprojThreshold=2.,maxIters=1200)
    if transform is None:
        return None
    good=mask.ravel().astype(bool)
    scale=np.linalg.norm(transform[0,:2])
    if good.sum()<9 or good.mean()<.5 or not .72<scale<1.4:
        return None
    pts=a[u][good]
    if cv2.contourArea(cv2.convexHull(pts))<450:
        return None
    return i,j,transform,pts,b[v][good]


def register(split, names, embedding_path, workers=4):
    cv2.setNumThreads(1)
    names=sorted(names)
    with np.load(embedding_path,allow_pickle=True) as embed:
        tag='tr' if split=='train' else 'te'
        by_frame=dict(zip(embed[tag],embed['E'+tag]))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        features=list(pool.map(lambda f:describe(split,f),names))
        pairs=set()
        for matrix,k,minimum in [(np.stack([by_frame[f] for f in names]),12,.93),
                                  (np.stack([item[2] for item in features]),12,.82)]:
            matrix=matrix/np.maximum(np.linalg.norm(matrix,axis=1,keepdims=True),1e-8)
            sim=matrix@matrix.T
            np.fill_diagonal(sim,-1)
            for a,row in enumerate(sim):
                for b in np.argsort(-row)[:k]:
                    if row[b]>=minimum:
                        pairs.add(tuple(sorted((a,int(b)))))
        result=[]
        for item in pool.map(lambda p:pair_transform(p,features),sorted(pairs)):
            if item is not None:
                a,b,warp,pa,pb=item
                result.append((names[a],names[b],warp,pa,pb))
    return result
