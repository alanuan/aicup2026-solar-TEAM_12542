"""Collect direct IR observations of a panel and project corroborating outlines."""
from collections import defaultdict
import cv2
import numpy as np
from scipy.spatial import cKDTree
from boundary import quadrilateral


def apply(matrix,q):
    return np.asarray(q)@matrix[:,:2].T+matrix[:,2]


def overlap(a,b):
    intersection=cv2.intersectConvexConvex(np.float32(a),np.float32(b))[0]
    return max(0.,intersection)/max(1e-7,cv2.contourArea(np.float32(a))+cv2.contourArea(np.float32(b))-intersection)


class Scene:
    def __init__(self,entries,img):
        self.img=img
        self.polys=[quadrilateral(p) for p,s,e in entries]
        self.scores=np.array([s if e<=.91 else 0. for p,s,e in entries])
        self.centers=np.float32([p.mean(0) if p is not None else [-1e5,-1e5] for p in self.polys]).reshape(-1,2)
        self.tree=cKDTree(self.centers)

    def match(self,q):
        if not len(self.polys):
            return None
        _,indices=self.tree.query(q.mean(0),k=min(3,len(self.polys)))
        best,j=max(((overlap(q,self.polys[i]),int(i)) for i in np.atleast_1d(indices) if self.polys[i] is not None),
                   default=(0.,-1))
        return j if best>=.5 else None

    def visible(self,q):
        h,w=self.img.shape
        if q[:,0].min()<0 or q[:,1].min()<0 or q[:,0].max()>=w or q[:,1].max()>=h:
            return False
        # Strong evidence of visibility needs almost the entire interior on a panel.
        t=np.linspace(.10,.90,5,dtype=np.float32)
        points=(1-t[:,None,None])*((1-t[:,None])*q[0]+t[:,None]*q[1])[None]+t[:,None,None]*((1-t[:,None])*q[3]+t[:,None]*q[2])[None]
        x,y=np.rint(points).astype(int).transpose(2,0,1)
        return (self.img[y,x]>12).mean()>=.96


def neighbors(links):
    d=defaultdict(list)
    for a,b,mat,pa,pb in links:
        inv=cv2.invertAffineTransform(mat)
        d[a].append((b,mat,inv,pa));d[b].append((a,inv,mat,pb))
    return d


