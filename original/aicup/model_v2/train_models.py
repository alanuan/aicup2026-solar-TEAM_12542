from pathlib import Path
import numpy as np
from common import data
from learning import patch_input,peer_reference,Classifier


def fit_task(args):
    cache,frames,groups,mod,out=args
    blocks=[];targets=[];sources=[];flight=[]
    rng=np.random.default_rng(143)
    for f in frames:
        with np.load(cache/f'{f}_{mod}.npz',allow_pickle=False) as z:
            m=z['maps'];labels=z['label']
            if not len(m):continue
            ref=peer_reference(m);negative=np.flatnonzero(labels==0)
            idx=np.r_[np.flatnonzero(labels>0),rng.choice(negative,min(len(negative),10),replace=False)]
            for typ,(a,lbl) in enumerate(((m[idx],labels[idx]),(z['jm'],labels[z['ji']]),(z['sm'],z['sl']))):
                if not len(a):continue
                blocks.append(patch_input(a,ref).astype(np.float16));targets.append(lbl)
                sources.extend([typ]*len(lbl));flight.extend([groups[f]]*len(lbl))
    features=np.concatenate(blocks);del blocks
    model=Classifier.fit(features,np.concatenate(targets),np.asarray(sources),np.asarray(flight),mod)
    out.mkdir(parents=True,exist_ok=True)
    model.save(out/f'{mod}.npz')
    return mod


def train(cache,groups,splits,out,workers):
    for name,valid in splits:
        train_ids=sorted(f for f,g in groups.items() if g not in valid)
        tasks=[(cache,train_ids,groups,m,out/name) for m in data.MODS]
        for mod in data.parallel(fit_task,tasks,min(workers,2)):print("Trained",name,mod,flush=True)
