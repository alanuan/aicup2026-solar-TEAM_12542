"""Cut the module crops used to train the v16 heads from the official training and test photos.

Usage:  python make_crops.py --train <folder with train/EO, train/IR> --test <folder with test/EO, test/IR>
Writes original/aicup/dual_defect_v16/assets/crops.zip (28,270 crops). Only needed before `python train.py heads`.
"""
import argparse
import gzip
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

from io_utils import V16


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--test', type=Path, required=True)
    args = parser.parse_args()
    train, test = args.train.resolve(), args.test.resolve()
    train = train/'train' if (train/'train').is_dir() else train
    test = test/'test' if (test/'test').is_dir() else test
    for folder in (train/'EO/label', train/'IR/label', train/'EO/image', train/'IR/image', test/'EO/image', test/'IR/image'):
        if not folder.is_dir():
            parser.error(f'Missing folder: {folder}')
    import prepare_local
    target = V16/'assets/crops.zip'
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        prepare_local.common.TRAIN, prepare_local.common.TEST = str(train), str(test)
        prepare_local.ASSETS = Path(folder)
        prepare_local.cv2.setNumThreads(1)
        prepare_local.build()
        with gzip.open(Path(folder)/'manifest.json.gz', 'rt', encoding='utf-8') as ours, \
             gzip.open(V16/'assets/manifest.json.gz', 'rt', encoding='utf-8') as packed:
            new, old = json.load(ours), json.load(packed)
        order = lambda m: [(p['mod'], p['frame'], p['group']) for p in m['panels']]
        if order(new) != order(old) or new['samples'] != old['samples']:
            raise SystemExit('The crops do not match the packaged module table. Please use the official photos and labels.')
        with zipfile.ZipFile(Path(folder)/'crops.zip') as archive:
            count = len(archive.namelist())
        shutil.copyfile(Path(folder)/'crops.zip', target)
    print(f'{count} crops written to {target}')


if __name__ == '__main__':
    main()
