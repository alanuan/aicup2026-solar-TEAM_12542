"""Compare a group-held-out visual verifier with v8 on identical detector candidates."""
import json
import math
import numpy as np

from images import HERE, mv
from verifier import predict
from precision import attach
from validate import load_links, observation_subset
from evaluate import decisions, evaluate, prepare


def load_scores(split):
    path=HERE/(split+'_logits.npz')
    with np.load(path) as data:
        return {(str(f),int(k)):x for f,k,x in zip(data['frame'],data['k'],data['logits'])}


def score_split(frames,links,scores):
    attach(frames,*links)
    for f in frames:
        for r in f['rows']:
            r['base']=r['score']
            r['v8']=r['reviewed']
            a,rank=scores[f['frame'],r['k']]
            r['visual']=float(a)
            r['relative']=float(rank)
    for field,weight in [('fused',1.),('shrink',.5)]:
        for f in frames:
            for r in f['rows']:
                adjusted=mv.study.logit(r['base']) + weight*np.clip(r['visual'],-4.,4.)
                r['score']=1/(1+math.exp(-adjusted))
        attach(frames,*links)
        for f in frames:
            for r in f['rows']:
                r[field]=r['reviewed']
                r['score']=r['base']


if __name__=='__main__':
    frames=mv.load_frames('train')
    scores=load_scores('train')
    geometry=prepare(frames)
    links=load_links('train')
    for density in (1,2,4,0):
        score_split(frames,observation_subset(frames,links,density,0),scores)
        for field in ('v8','fused','shrink'):
            z=evaluate(frames,geometry,field,.50)
            print(density,field,z['ALL'],[(g,z[g]['tp'],z[g]['fp']) for g in ('G01','G04','G07')])
