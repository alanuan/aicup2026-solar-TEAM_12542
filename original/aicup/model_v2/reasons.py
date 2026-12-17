"""Retrieve a representative Chinese diagnosis from each training-fold cause family."""
from collections import Counter, defaultdict
import json
from math import sqrt
from common import data
from patches import reason_family
from predict2 import REASONS

def grams(text):
    clean=''.join(ch for ch in text if ch.isalnum())
    return Counter([*clean,*[clean[k:k+2] for k in range(len(clean)-1)]])

def similarity(a,b):
    return sum(v*b.get(k,0) for k,v in a.items())/max(1,sqrt(sum(x*x for x in a.values())*sum(x*x for x in b.values())))

def learn(root,frames):
    result={}
    for mod in data.MODS:
        counts=defaultdict(Counter)
        for frame in frames:
            file=root/'9_16_train_set/train'/mod/'label'/f'{frame}.json'
            for item in json.loads(file.read_bytes())['shapes']:
                text=item.get('reason')
                if item['label']==data.ANOMALY[mod] and text:
                    counts[reason_family(mod,item['label'],text)][text.strip()]+=1
        labels=[]
        for kind,default in enumerate(REASONS[mod],1):
            pool=counts[kind]
            if pool:
                vectors={text:grams(text) for text in pool}
                prior=grams(default)
                def rank(text):
                    return (.78*sum(similarity(vectors[text],vector)*pool[t] for t,vector in vectors.items())/sum(pool.values())
                            +.22*similarity(vectors[text],prior))
                labels.append(max(sorted(pool),key=rank))
            else:
                labels.append(default)
        result[mod]=labels
    return result
