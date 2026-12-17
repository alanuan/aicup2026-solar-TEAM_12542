from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json
import tempfile

from experiment import HERE, ROOT, dataset, select, read, old, revise


def build():
    data,_=dataset()
    rows,X=data['IR','test']
    base=old.adjusted('IR',rows,X[:,0],read(ROOT/'dual_defect_v12/aligned_votes.json.gz'))
    new=revise(rows,base,read(HERE/'ir_test_links.json.gz'))
    thresholds={v:float(min(s[select('IR',rows,s,909)])) for v,s in [('v12',base),('v13',new)]}
    prefix='hotspot_v13_gpu_check/'
    destination=ROOT.parent/'hotspot_v13_gpu_check.zip'
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        tmp=Path(folder)/destination.name
        with ZipFile(ROOT/'hotspot_v11_gpu_check.zip') as src,ZipFile(tmp,'w',ZIP_DEFLATED) as dst:
            for path in src.namelist():
                item=path.split('/',1)[1]
                if item in ('consensus.py','boundary.py','evidence.py','server_evaluation.py','伺服器說明.txt'):
                    continue
                content=src.read(path)
                if item=='server_check.py':
                    code=content.decode()
                    assert code.count('np.argsort(-prob)[:6]')==1
                    code=code.replace('np.argsort(-prob)[:6]','np.argsort(-prob)[:15]').replace('hotspot_v11_gpu_results.json','hotspot_v13_gpu_results.json')
                    compile(code,item,'exec')
                    content=code.encode()
                dst.writestr(prefix+item,content)
            for name in ['policy.py','server_evaluation.py']:
                dst.write(HERE/name,prefix+name)
            dst.writestr(prefix+'deployment.json',json.dumps(thresholds))
        with ZipFile(tmp) as check:
            assert check.testzip() is None
        tmp.replace(destination)
    print(destination,thresholds)

if __name__=='__main__':
    build()
