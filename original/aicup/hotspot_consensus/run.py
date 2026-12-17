"""Reproduce the V10 -> V11 IR comparison and create the competition JSON."""
from pathlib import Path
import gzip
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'model_v3'),str(ROOT/'hotspot_review')]
import run_local as v10
import common
import decide
import review
from consensus import predict
from register_ir import register


def links_for(split,frames):
    return register(split,frames,Path(common.OUT)/'scene_embed.npz')


def score(data,links):
    masks,polys=predict(data,links,'train')
    truth={f:[s for s in common.load_shapes('IR',f) if s['label']=='hotspot'] for f in data}
    return {'v10':review.measure({f:r[0] for f,r in data.items()},truth,{f:r[3] for f,r in data.items()}),
            'v11':review.measure(polys,truth,masks)}


def validation(expert):
    rec,raw,smooth=v10.inputs('train')
    data={}; sparse={}
    selected=set(sorted(raw,key=lambda f:hashlib.sha256(('IR-sparse-check/'+f).encode()).digest())[:len(raw)//4])
    for r in rec:
        f=r['frame'];p=r['IR']['polys'];s=review.align(p,expert[f])
        for dest,t in [(data,smooth[f]),(sparse,raw[f])]:
            if dest is sparse and f not in selected:
                continue
            flags=review.revise(t,s,review.select(t,.99),t,.99)
            dest[f]=(p,t,s,flags)
    result={'detector_fold_A':score(data,links_for('train',data)),
            'sparse_quarter_no_external_views':score(sparse,links_for('train',sparse))}
    sys.path.insert(0,str(ROOT/'model_v3/vlm'))
    import combine
    cnn=combine.ours_oof()
    vlm=combine.read(str(Path(combine.R)/'foldB_heldout.jsonl'))
    ids=defaultdict(dict)
    for m in map(json.loads,Path(combine.META).read_text().splitlines()):
        key=('IR',m['frame'],m['k'])
        if m['split']=='train' and m['mod']=='IR' and m['kind']!='synthetic' and m['id'] in vlm and key in cnn:
            ids[m['frame']][m['k']]=vlm[m['id']]
    panels={}
    for f,items in ids.items():
        order=sorted(items);shapes=common.load_shapes('IR',f);p=[shapes[i]['points'] for i in order]
        t=np.array([cnn['IR',f,i] for i in order]);s=review.align(p,expert[f])
        cv=np.minimum(t,[items[i] for i in order]);base=review.select(cv,review.VLM_THRESHOLD)
        panels[f]=(p,t,s,review.revise(t,s,base,cv))
    links=links_for('train',panels)
    m,_=predict(panels,links,'train')
    # These examples already use annotated outlines. Compare only class decisions.
    res={}
    for version,d in [('v10',{f:r[3] for f,r in panels.items()}),('v11',m)]:
        tp=fp=fn=0
        for f,chosen in d.items():
            labels=common.load_shapes('IR',f)
            truth=np.array([labels[i]['label']=='hotspot' for i in sorted(ids[f])])
            tp+=sum(truth&chosen);fp+=sum(~truth&chosen);fn+=sum(truth&~chosen)
        res[version]=dict(tp=int(tp),fp=int(fp),fn=int(fn))
    result['fold_B_annotated_panel_classification']=res
    return result


def submission(expert):
    desktop=ROOT.parent;base=json.loads((desktop/'submission_v10_hotspot_review.json').read_bytes())
    records,_,smoothed=v10.inputs('test')
    data={};meta={}
    for r in records:
        if r['ir_color']:continue
        f=r['frame'];p=r['IR']['polys'];items=base[common.test_key('IR',f)]
        assert [v['points'] for v in items]==p
        data[f]=(p,smoothed[f],review.align(p,expert[f]),np.array([z['label']=='hotspot' for z in items],bool))
        meta[f]=r
    masks,polys=predict(data,links_for('test',data),'test')
    site={'site':json.loads((Path(common.OUT)/'scene_match_test.json').read_bytes())}
    added=removed=0
    for f,(p,_,_,before) in data.items():
        key=common.test_key('IR',f);items=base[key];after=masks[f];eo=base[common.test_key('EO',f)]
        added+=int(sum(after&~before));removed+=int(sum(before&~after))
        for i in np.flatnonzero(before|after):
            if not after[i]:
                items[i]=dict(label='solar_panel',points=p[i]);continue
            reason=items[i].get('reason')
            if not reason:
                match=meta[f]['corr'][i]
                family=decide.site_family(site,f,'IR') or ('hot_breakage' if match>=0 and eo[match]['label']=='crack' else 'hot_microcrack')
                reason=decide.REASONS[family]
            items[i]=dict(label='hotspot',points=polys[f][i],reason=reason)
    out=desktop/'submission_v11_hotspot_consensus.json'
    with tempfile.NamedTemporaryFile(dir=desktop,suffix='.json',mode='w',encoding='utf8') as tmp:
        json.dump(base,tmp,ensure_ascii=False,separators=(',',':'),allow_nan=False);tmp.flush()
        subprocess.run([sys.executable,str(ROOT/'author-kit_1012/make_submission.py'),'--check',tmp.name],check=True)
        if out.exists():
            if Path(tmp.name).read_bytes()!=out.read_bytes():raise FileExistsError(out)
        else:os.link(tmp.name,out)
    return dict(added=added,removed=removed,scope=len(data))


if __name__=='__main__':
    with gzip.open(ROOT/'hotspot_review/expert_scores.json.gz','rt') as fp:ex=json.load(fp)
    report=validation(ex['train'])
    report['test']=submission(ex['test'])
    tmp=HERE/'validation.tmp'
    tmp.write_text(json.dumps(report,indent=2)+'\n');tmp.replace(HERE/'validation.json')
    print(json.dumps(report),flush=True)
