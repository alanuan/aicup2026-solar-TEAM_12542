"""Run the original v2 held-out training and keep all three model and proposal checkpoints."""
import argparse
from pathlib import Path
import shutil
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'original/aicup/model_v2'))


def rebuild(cfg):
    import run
    dest=cfg.out.resolve()
    if dest.exists():
        raise FileExistsError(f'Choose a new output directory: {dest}')
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        work=Path(tmp)
        cache=work/'cache'
        cache.mkdir()
        run.run('validate',cfg.data_root.resolve(),cache,work/'report',cfg.workers)
        result=work/'result'
        result.mkdir()
        for number in range(1,4):
            fold=f'fold{number}'
            shutil.copytree(cache/fold,result/fold)
            shutil.copy2(cache/f'proposal_fold{number}/model.zip',result/fold/'proposals.zip')
        shutil.copy2(work/'report/validation.json',result/'validation.json')
        result.rename(dest)
    print('Saved checkpoints:',dest)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    if a.workers<1: p.error('--workers must be positive')
    rebuild(a)
