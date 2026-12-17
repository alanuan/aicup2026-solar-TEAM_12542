"""Fit the four sides of an IR module to the local brightness transitions."""
import cv2
import numpy as np


def quadrilateral(poly):
    p=np.float32(poly)
    hull=cv2.convexHull(p).reshape(-1,2)
    if len(hull)<3 or cv2.contourArea(hull)<4:
        return None
    if len(hull)!=4:
        length=cv2.arcLength(hull,True)
        for fraction in (.012,.025,.045,.07):
            approx=cv2.approxPolyDP(hull,length*fraction,True).reshape(-1,2)
            if len(approx)==4:
                hull=approx
                break
        else:
            hull=cv2.boxPoints(cv2.minAreaRect(hull))
    if cv2.contourArea(hull,oriented=True)<0:
        hull=hull[::-1]
    return hull


def sample_edges(img, poly):
    q=quadrilateral(poly)
    if q is None:
        return None
    direction=np.roll(q,-1,axis=0)-q
    length=np.linalg.norm(direction,axis=1)
    if min(length)<4:
        return None
    normal=np.column_stack((direction[:,1],-direction[:,0]))/length[:,None]
    t=np.linspace(.12,.88,15,dtype=np.float32)-.5
    midpoint=q+direction*.5
    source=midpoint[:,None,:]+t[None,:,None]*direction[:,None,:]
    offsets=np.linspace(-6.,6.,49,dtype=np.float32)
    xy=source[:,:,None,:]+normal[:,None,None,:]*offsets[None,None,:,None]
    sampled=cv2.remap(img,xy[...,0].reshape(-1,49),xy[...,1].reshape(-1,49),
                      cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(4,len(t),-1).astype(np.float32)
    return q,midpoint,direction,normal,length,t,source,offsets,sampled


def reconstruct(sample, displacement, img_shape):
    q,mid,dr,n,length,t,*_=sample
    shift=np.median(displacement,axis=1)
    slopes=np.zeros(4)
    for i in range(4):
        d=displacement[i]; valid=np.abs(d-shift[i])<=max(.8,2.5*np.median(np.abs(d-shift[i])))
        if valid.sum()>=6:
            slope,intercept=np.polyfit(t[valid],d[valid],1)
            slopes[i]=np.clip(slope,-.15*length[i],.15*length[i]);shift[i]=intercept
    adjusted=mid+n*shift[:,None]
    directions=dr+n*slopes[:,None]
    normals=np.column_stack((directions[:,1],-directions[:,0]))/np.linalg.norm(directions,axis=1)[:,None]
    rhs=np.sum(adjusted*normals,axis=1)
    matrix=np.stack((np.roll(normals,1,axis=0),normals),axis=1)
    if np.min(np.abs(np.linalg.det(matrix)))<.35:
        return q.tolist()
    pts=np.linalg.solve(matrix,np.stack((np.roll(rhs,1),rhs),axis=1)[...,None]).squeeze(-1)
    pts=np.clip(pts,[0.,0.],[img_shape[1]-1,img_shape[0]-1])
    return pts.tolist() if np.isfinite(pts).all() else q.tolist()


def offsets_default(sample, inset=.4):
    q,mid,d,n,length,t,src,x,I=sample
    inner=np.quantile(I[:,:,:18],.8,axis=2)
    # The module is brighter than its black surroundings/depressions at shared edges.
    drop=(I[:,:,:-4]-I[:,:,4:])
    step_cost=.8*np.abs(x[2:-2])
    limited=np.abs(x[2:-2]) <= min(5.,max(2.,.14*min(length)))
    objective=np.where(limited,drop-step_cost,-1e5)
    best=np.argmax(objective,axis=2)
    strength=np.take_along_axis(drop,best[:,:,None],axis=2)[:,:,0]
    pos=x[2:-2][best]
    dark=np.take_along_axis(I,np.minimum(best+5,I.shape[2]-1)[:,:,None],axis=2)[:,:,0]<np.maximum(15,inner*.35)
    return np.where(strength>np.maximum(4,inner*.035),pos-np.where(dark,inset,0),0.)


def refine(img,p,inset=.4):
    sample=sample_edges(img,p)
    return p if sample is None else reconstruct(sample,offsets_default(sample,inset),img.shape)
