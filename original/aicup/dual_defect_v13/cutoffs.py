"""Replay the actual submission score cutoffs on archived development predictions."""
from next_step import add_texture
from experiment import (HERE,ROOT,old,read,dataset,train_eo,revise,select,common,measure,
                        geometry,thermal_links,registrations)
import numpy as np
import json
from collections import Counter


def accepted(rows,scores,cutoff,cap):
    used=Counter()
    ids=[]
    for i in np.argsort(-scores,kind='stable'):
        if scores[i]<cutoff:
            break
        f=rows[i]['frame']
        if used[f]<cap:
            ids.append(i)
            used[f]+=1
    return ids


def main():
    votes=read(ROOT/'dual_defect_v12/aligned_votes.json.gz')
    data,recs=dataset()
    report={}
    for mod in ('EO','IR'):
        rs,X=data[mod,'test']
        base=old.adjusted(mod,rs,X[:,0],votes)
        links=read(HERE/(mod.lower()+'_test_links.json.gz'))
        final=revise(rs,add_texture(rs,base,'test') if mod=='EO' else base,links)
        cuts={name:float(min(s[select(mod,rs,s,old.BUDGET[mod])])) for name,s in [('v12',base),('v13',final)]}
        if mod=='EO':
            rs,base,frames=train_eo(votes)
            g=common.groups()
            links=[e for e in read(ROOT/'crack_precision/train_links.json.gz') if g[e[0]]==g[e[2]]]
            final=revise(rs,add_texture(rs,base,'train'),links)
            truth={f:[s for s in common.load_shapes('EO',f) if s['label']=='crack'] for f in frames}
        else:
            rs,X=data[mod,'train']
            p={f:common.load_shapes('IR',f) for f in {r['frame'] for r in rs}}
            rs=[dict(r,poly=p[r['frame']][r['k']]['points']) for r in rs]
            g=common.groups()
            links=thermal_links(rs,[e for e in registrations('train',None) if g[e[0]]==g[e[1]]])
            base=old.adjusted('IR',rs,X[:,0],votes)
            final=revise(rs,base,links)
        vals={}
        for name,s in [('v12',base),('v13',final)]:
            ids=accepted(rs,s,cuts[name],old.NEW_CAP[mod])
            if mod=='EO':
                outlines=geometry(mod,rs,ids,'train') if name=='v13' else {}
                scores=measure(mod,rs,ids,truth,outlines)
            else:
                tp=sum(rs[i]['label'] for i in ids)
                scores=dict(TP=tp,FP=len(ids)-tp,FN=sum(r['label'] for r in rs)-tp)
            vals[name]=dict(cutoff=cuts[name],**scores)
        report[mod]=vals
    print(report)
    (HERE/'submission_cutoff_check.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':
    main()
