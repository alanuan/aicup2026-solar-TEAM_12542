"""Publish the locally checked submission and self-contained server bundle to Desktop."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
DESKTOP = HERE.parent.parent
CODE = ('prepare_local.py','encoder.py','fit.py','metric.py','evaluate_v16.py','visual_neighbors.py',
        'normal_reference.py','calibrate.py','run_v16.py','compare_backbones.py','compare_gpu.py',
        'run_server.sh','predict_local.py','使用說明.txt','package_local.py')


def checksum(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def copy_atomic(src, dest):
    if dest.exists() and checksum(src) == checksum(dest):
        return
    with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as tmp, src.open('rb') as inp:
        temp = Path(tmp.name)
        shutil.copyfileobj(inp,tmp)
    temp.replace(dest)


def main():
    work = HERE/'work_resnet18'
    report = json.loads((work/'report.json').read_text())
    name = report['recommended']
    source = work/name
    if name != 'submission_v16_resnet18.json' or checksum(source) != report['submissions'][name]['sha256']:
        raise ValueError('Local model and release file disagree')
    ref = HERE/'reference'
    ref.mkdir(exist_ok=True)
    for orig, target in [('report.json','resnet18_report.json'),('selected_evidence.npz','resnet18_evidence.npz'),
                         ('EO_012_head.pt','EO_resnet18_head.pt'),('IR_012_head.pt','IR_resnet18_head.pt')]:
        copy_atomic(work/orig, ref/target)
    files = [HERE/f for f in CODE]
    files += [HERE/'assets'/f for f in ('crops.zip','manifest.json.gz','make_submission.py','test_images.csv','v13.json.gz')]
    files += [ref/f for f in ('resnet18-f37072fd.pth','resnet18_report.json','resnet18_evidence.npz',
                              'EO_resnet18_head.pt','IR_resnet18_head.pt')]
    sums = HERE/'SHA256SUMS.txt'
    text = ''.join(f'{checksum(f)}  {f.relative_to(HERE).as_posix()}\n' for f in sorted(files))
    sums.write_text(text, encoding='utf-8')
    destination = DESKTOP/'solar_v16_server.zip'
    with tempfile.NamedTemporaryFile(dir=DESKTOP, suffix='.zip.tmp', delete=False) as handle:
        tmp = Path(handle.name)
    try:
        with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
            for file in [*files,sums]:
                method = zipfile.ZIP_STORED if file.name=='crops.zip' else zipfile.ZIP_DEFLATED
                archive.write(file,'solar_v16_server/'+file.relative_to(HERE).as_posix(),compress_type=method)
        with zipfile.ZipFile(tmp) as archive:
            if archive.testzip() is not None:
                raise IOError('Server bundle CRC verification failed')
        tmp.replace(destination)
    finally:
        tmp.unlink(missing_ok=True)
    target = DESKTOP/name
    if target.exists() and checksum(target) != checksum(source):
        raise FileExistsError(f'A different existing submission has the same name: {target}')
    copy_atomic(source, target)
    print(target, checksum(target))
    print(destination, destination.stat().st_size, checksum(destination))


if __name__=='__main__':
    main()
