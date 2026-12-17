"""Build the V11 validation add-on from the released V10 validation bundle."""
from pathlib import Path
import gzip,json,io,os,tempfile,zipfile
from run import common, links_for, HERE, ROOT, v10


def build():
    origin=ROOT.parent/'hotspot_gpu_check.zip'
    out=ROOT.parent/'hotspot_v11_gpu_check.zip'
    groups=common.groups()
    # Search within each detector's held-out split, as in the local comparison.
    registered=[]
    for names in ([f for f in groups if groups[f] in v10.FOLD_A],[f for f in groups if groups[f] not in v10.FOLD_A]):
        registered.extend(links_for('train',names))
    rows=[[a,b,m.tolist(),pa.tolist(),pb.tolist()] for a,b,m,pa,pb in registered]
    prefix='hotspot_v11_gpu_check/'
    with tempfile.NamedTemporaryFile(dir=out.parent,suffix='.zip') as temp:
        with zipfile.ZipFile(origin) as src,zipfile.ZipFile(temp.name,'w',zipfile.ZIP_DEFLATED) as dst:
            for z in src.infolist():
                name=z.filename.split('/',1)[1]
                if name=='伺服器說明.txt':continue
                content=src.read(z)
                if name=='server_check.py':
                    code=content.decode()
                    start=code.index('def evaluate(');end=code.index('def main():',start)
                    code=code[:start]+'from server_evaluation import evaluate\n\n\n'+code[end:]
                    code=code.replace("HERE/'hotspot_gpu_results.json'","HERE/'hotspot_v11_gpu_results.json'")
                    content=code.encode()
                dst.writestr(prefix+name,content)
            for name in ('server_evaluation.py','consensus.py','evidence.py','boundary.py','伺服器說明.txt'):
                dst.write(HERE/name,prefix+name)
            dst.writestr(prefix+'assets/registered_ir.json.gz',gzip.compress(json.dumps(rows,separators=(',',':')).encode()))
        with zipfile.ZipFile(temp.name) as z:
            if z.testzip():raise ValueError('Damaged archive')
        os.link(temp.name,out)
    print(out,flush=True)


if __name__=='__main__':
    build()
