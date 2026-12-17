import numpy as np
from common import data,vision
from dataset import load_polys
import detail,patches


def extract(args):
    root,cache,folder,frame,split=args
    ims=data.images(root/('9_16_train_set/train' if split=='train' else '9_30_test_set/test'),frame)
    for j,(im,mod) in enumerate(zip(ims,data.MODS)):
        name=f'{frame}_{mod}.npz';output={}
        if split=='train':
            with np.load(cache/'gt'/name) as z:
                gt=load_polys(z);labels=z['label']
            output['gt']=detail.encode(im,gt)
            with np.load(cache/'base'/name) as z:
                cand=load_polys(z);iou=z['iou']
            rng=np.random.default_rng(450+int(frame.split('_')[-1])+j)
            sel=[];yl=[]
            if cand and gt:
                ca=vision.areas(cand);ga=vision.areas(gt);nom=np.percentile(ga,65)
                idx=iou.argmax(1)
                for g in range(len(gt)):
                    c=idx[g]
                    if iou[g,c]>=.58 and (labels[g] or rng.random()<min(1,5/len(gt))):
                        sel.append(c);yl.append(labels[g])
                valid=(iou.max(0)<.48)&(ca>nom*.18)&(ca<nom*2.7)
                if np.any(labels>0):valid &= iou[labels>0].max(0)<.09
                pool=np.flatnonzero(valid)
                hard=rng.choice(pool,min(len(pool),8),replace=False)
                sel.extend(hard);yl.extend([0]*len(hard))
            pp=[cand[i] for i in sel]
            output['hard']=detail.encode(im,pp);output['hm']=patches.maps(im,pp);output['hl']=np.array(yl,int)
        with np.load(folder/name) as z:pred=load_polys(z)
        output['det']=detail.encode(im,pred)
        np.savez(cache/('detail_'+split)/name,**output)
    return frame


def prepare(root,cache,folder,frames,split,workers):
    detail.build();out=cache/('detail_'+split);out.mkdir(exist_ok=True)
    tasks=[(root,cache,folder,f,split) for f in frames if not all((out/f'{f}_{m}.npz').exists() for m in data.MODS)]
    for i,_ in enumerate(data.parallel(extract,tasks,workers),1):
        if i%150==0:print(split,"high-resolution signatures",i,len(tasks),flush=True)
