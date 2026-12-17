"""Export the paired changes supported by the V12/V13 development comparison."""
import subprocess
import tempfile
from pathlib import Path

import json
import sys
from experiment import HERE, ROOT, MODEL, dataset, select, read, revise, common, geometry, old, registrations, thermal_links
from next_step import add_texture


def main():
    desktop=ROOT.parent
    baseline=json.loads((desktop/'submission_v12_dual_defect.json').read_bytes())
    output=dict(baseline)
    votes=read(ROOT/'dual_defect_v12/aligned_votes.json.gz')
    data,recs=dataset()
    keep={}
    new_polys={}
    summary={}
    for mod in ('EO','IR'):
        rows,X=data[mod,'test']
        rows=[dict(r,poly=recs[r['frame']][mod]['polys'][r['k']]) for r in rows]
        base=old.adjusted(mod,rows,X[:,0],votes)
        previous={(f,k) for f in recs for k,v in enumerate(baseline[common.test_key(mod,f)]) if v['label']==old.LABEL[mod]}
        keys=lambda ids:{(rows[i]['frame'],rows[i]['k']) for i in ids}
        assert keys(select(mod,rows,base,old.BUDGET[mod]))==previous
        if mod=='EO':
            before_views=add_texture(rows,base,'test')
            links=read(HERE/'eo_test_links.json.gz')
        else:
            before_views=base
            cache=HERE/'ir_test_links.json.gz'
            links=read(cache) if cache.exists() else thermal_links(rows,registrations('test',recs))
        sc=revise(rows,before_views,links)
        ids=select(mod,rows,sc,old.BUDGET[mod])
        keep[mod]=keys(ids)
        refined=geometry(mod,rows,ids,'test') if mod=='EO' else {}
        for i,q in refined.items():
            r=rows[i]
            if q!=r['poly']:
                new_polys[r['frame'],r['k']]=q
        summary[mod]=dict(selected=len(ids),promoted=len(keep[mod]-previous),demoted=len(previous-keep[mod]),
                          refined=len(new_polys) if mod=='EO' else 0,links=len(links))
    sites={'site':json.loads((MODEL/'output/scene_match_test.json').read_bytes())}
    for f,rec in recs.items():
        linked={int(k) for i,k in enumerate(rec['corr']) if k>=0 and (f,i) in keep['IR']}
        for mod in ('EO','IR'):
            key=common.test_key(mod,f)
            values=[]
            for k,orig in enumerate(baseline[key]):
                obj=orig.copy()
                if (f,k) in keep[mod]:
                    if obj['label']!=old.LABEL[mod]:
                        fam=old.decide.site_family(sites,f,mod) or old.decide.UNIVERSAL[mod]
                        if not old.decide.site_family(sites,f,mod):
                            if mod=='EO' and k in linked:
                                fam='crack_conductive'
                            if mod=='IR' and (f,rec['corr'][k]) in keep['EO']:
                                fam='hot_breakage'
                        obj.update(label=old.LABEL[mod],reason=old.decide.REASONS[fam])
                    if mod=='EO' and (f,k) in new_polys:
                        obj['points']=new_polys[f,k]
                elif obj['label']!= 'solar_panel':
                    obj.update(label='solar_panel')
                    obj.pop('reason',None)
                values.append(obj)
            output[key]=values
    path=desktop/'submission_v13_dual_defect.json'
    kit=ROOT/'author-kit_1012'
    with tempfile.NamedTemporaryFile(dir=desktop,mode='w',encoding='utf-8',delete=False) as handle:
        tmp=Path(handle.name)
        json.dump(output,handle,allow_nan=False,ensure_ascii=False,separators=(',',':'))
    try:
        subprocess.run([sys.executable,str(kit/'make_submission.py'),'--check',str(tmp),'--test-images',str(kit/'test_images.csv')],check=True)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    (HERE/'submission_changes.json').write_text(json.dumps(summary,indent=2))
    print(summary)

if __name__=='__main__':
    main()
