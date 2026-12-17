from pathlib import Path
import json
import numpy as np
from common import ROOT, data, vision
import patches


def save_polys(polys):
    n=np.asarray([len(p) for p in polys],np.int32)
    a=np.zeros((len(n),max(2,max(n,default=2)),2),np.float32)
    for i,p in enumerate(polys):a[i,:len(p)]=p
    return a,n


def load_polys(d):
    return [p[:n] for p,n in zip(d["coords"],d["lengths"])]


def extract_training(args):
    root, folder, frame=args
    images=data.images(root/"9_16_train_set/train",frame)
    for j,(mod,im) in enumerate(zip(data.MODS,images)):
        ann=json.loads((root/"9_16_train_set/train"/mod/"label"/(frame+".json")).read_bytes())["shapes"]
        polys=[np.array(s["points"],np.float32) for s in ann]
        label=np.array([patches.cause(mod,s["label"],s.get("reason") or "") for s in ann],int)
        coords,lengths=save_polys(polys)
        m=patches.maps(im,polys)
        rng=np.random.default_rng(813*int(frame.split("_")[-1])+j)
        pos=np.flatnonzero(label); neg=np.flatnonzero(label==0)
        which=np.r_[pos,rng.choice(neg,min(len(neg),5),replace=False)]
        jit=rng.normal(0,.028,(len(which),4,2))
        jitmaps=patches.maps(im,[polys[i] for i in which],jit)
        synlab,synbase,syn=[],[],[]
        if len(neg):
            for k in range(1,4):
                for t in range(2):
                    idx=int(rng.choice(neg)); c=patches.rectify(im,polys[idx])
                    syn.append(patches.simulate(c,mod,k,rng));synbase.append(idx);synlab.append(k)
        sm=patches.features(syn).astype(np.float16) if syn else m[:0]
        np.savez(folder/f'{frame}_{mod}.npz',maps=m,coords=coords,lengths=lengths,label=label,
                 ji=which,jm=jitmaps,sm=sm,si=np.array(synbase,int),sl=np.array(synlab,int))
    return frame


def prepare(root,folder,workers):
    folder.mkdir(parents=True,exist_ok=True)
    frames=sorted(data.read_groups(root))
    tasks=[(root,folder,f) for f in frames if not all((folder/f'{f}_{m}.npz').exists() for m in data.MODS)]
    for i,_ in enumerate(data.parallel(extract_training,tasks,workers),1):
        if i%200==0:print("Patch training features",i,len(tasks),flush=True)


def infer_features(args):
    import geometry2
    root, split, folder, frame, seedpair=args
    ims=data.images(root/("9_16_train_set/train" if split=="train" else "9_30_test_set/test"),frame)
    for im,mod,objects in zip(ims,data.MODS,seedpair):
        original=[np.array(z['points'],np.float32) for z in objects]
        polys=geometry2.improve(im,original)
        coords,lengths=save_polys(polys)
        np.savez(folder/f'{frame}_{mod}.npz',maps=patches.maps(im,polys),coords=coords,lengths=lengths)
    return frame


def prepare_inference(root,split,seeds,folder,workers):
    folder.mkdir(parents=True,exist_ok=True)
    frames=sorted({key.split("/")[-1] for key in seeds})
    tasks=[(root,split,folder,f,[seeds[m+"/"+f] for m in data.MODS]) for f in frames
           if not all((folder/f'{f}_{m}.npz').exists() for m in data.MODS)]
    for i,_ in enumerate(data.parallel(infer_features,tasks,workers),1):
        if i%200==0:print(split,"inference features",i,len(tasks),flush=True)
