"""Validate crack texture evidence independently of thermal multi-view registration."""
from collections import defaultdict

from experiment import (HERE, ROOT, geometry, measure, select, train_eo, read, common)
import hashlib
import numpy as np
import json


def add_texture(rows, base, split):
    with np.load(HERE/(split+'_appearance.npz')) as d:
        lookup={(str(f),int(k)):v for f,k,v in zip(d['frame'],d['k'],d['logits'])}
    heads=np.array([lookup[r['frame'],r['k']] for r in rows])
    # Require support from both absolute texture and within-frame contrast for a large change.
    return base + np.clip(.5*(heads[:,0]+heads[:,1]),-3.,3.)


def main():
    votes=read(ROOT/'dual_defect_v12/aligned_votes.json.gz')
    rows,base,frames=train_eo(votes)
    new=add_texture(rows,base,'train')
    groups=common.groups()
    truth={f:[s for s in common.load_shapes('EO',f) if s['label']=='crack'] for f in frames}
    out={}
    for tag,subset in [('all',set(frames)),('half_density',{f for f in frames if hashlib.sha256(f.encode()).digest()[0]%2==0})]:
        gt={f:truth[f] for f in sorted(subset)}
        take=[i for i,r in enumerate(rows) if r['frame'] in subset]
        rs=[rows[i] for i in take]
        budget=sum(map(len,gt.values()))
        result={}
        for name,sc in [('v12',base[take]),('texture',new[take])]:
            ids=select('EO',rs,sc,budget)
            result[name]=measure('EO',rs,ids,gt,{})
            if tag=='all':
                stats={}
                for grp in sorted(set(groups.values())):
                    local_gt={f:regions for f,regions in gt.items() if groups[f]==grp}
                    local_ids=[i for i in ids if rs[i]['frame'] in local_gt]
                    if any(local_gt.values()) or local_ids:
                        stats[grp]=measure('EO',rs,local_ids,local_gt,{})
                result[name+'_groups']=stats
            if name=='texture':
                refined=geometry('EO',rs,ids,'train')
                result['texture_edges']=measure('EO',rs,ids,gt,refined)
        out[tag]=result
    (HERE/'crack_comparison.json').write_text(json.dumps(out,indent=2))
    print({k:{a:b for a,b in val.items() if not a.endswith('_groups')} for k,val in out.items()})

if __name__=='__main__':
    main()
