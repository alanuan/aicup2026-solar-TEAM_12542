"""Verify the released V16 by running inference and the original backbone selection."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile, ZIP_STORED
import cv2
import numpy as np

from io_utils import ROOT, V16, MODS, digest, read_pairs, released_inputs
from panel_crop import image_lut, crop_bytes

RESULTS = ROOT/'results'
VARIANTS = ('dinov2_base', 'dinov2_large')


def make_crops(pairs, assets):
    from encoder import manifest
    data = manifest()
    table = defaultdict(dict)
    for mod in MODS:
        for row in data['tables'][mod+'_test']:
            idx = row['image']
            frame = data['panels'][idx]['frame']
            table[mod,frame][idx] = row['poly']
    file_by_frame = {(m,p.path(m).stem): p.path(m) for p in pairs for m in MODS}
    with ZipFile(assets/'crops.zip', 'w', compression=ZIP_STORED) as archive:
        for (mod, frame), records in sorted(table.items()):
            path = file_by_frame[mod,frame]
            image = cv2.imread(str(path))
            if image is None:
                raise FileNotFoundError(path)
            lut = image_lut(image)
            for idx, poly in records.items():
                encoded, light = crop_bytes(image, poly, mod, lut)
                if not np.array_equal(light, data['panels'][idx]['light']):
                    raise ValueError(f'Image preprocessing differs for {mod}/{frame}, crop {idx}')
                archive.writestr(f'{idx}.jpg', encoded.tobytes())
    print(f'Rendered {sum(len(items) for items in table.values())} review crops from {len(table)} original images.', flush=True)


def reproduce(pairs, output):
    import compare_gpu
    import evaluate_v16
    import predict_local
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    expected = json.loads((RESULTS/'report.json').read_text())
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        temp = Path(folder)
        assets = temp/'assets'
        assets.mkdir()
        for name in ('manifest.json.gz', 'test_images.csv', 'make_submission.py'):
            (assets/name).symlink_to(V16/'assets'/name)
        if pairs is None:
            for name in ('crops.zip','v13.json.gz'):
                (assets/name).symlink_to(V16/'assets'/name)
            print('Recomputing from published V13 and the archived crops.', flush=True)
        else:
            lookup = defaultdict(dict)
            for pair in pairs:
                for mod in MODS:
                    lookup[pair.path(mod).stem][mod] = str(pair.path(mod))
            mapping = temp/'images.json'
            mapping.write_text(json.dumps(lookup))
            v13_file = temp/'submission_v13.json'
            subprocess.run([sys.executable, str(ROOT/'rebuild_v13.py'), str(mapping), str(v13_file)], check=True)
            with v13_file.open('rb') as source, gzip.open(assets/'v13.json.gz','wb') as dest:
                shutil.copyfileobj(source,dest)
            make_crops(pairs, assets)
        # Original feature computation, voting, export, and the official checker are unmodified.
        predict_local.ASSETS = assets
        evaluate_v16.ASSETS = assets
        resnet_json = temp/'resnet_inference.json'
        measured = predict_local.predict(resnet_json)
        compare = temp/'compare'
        compare.mkdir()
        for variant in VARIANTS:
            (compare/variant).symlink_to(RESULTS/variant, target_is_directory=True)
        compare_gpu.combine_runs(compare, list(VARIANTS))
        actual = json.loads((compare/'report.json').read_text())
        for key in ('recommended','sha256','compared','selected_backbones','selected_policies','changes_vs_v13'):
            if actual[key] != expected[key]:
                raise RuntimeError(f'Selection mismatch in {key}')
        if measured != actual['sha256'] or digest(compare/actual['recommended']) != measured:
            raise RuntimeError('Recomputed images and replayed candidate selection produced different submissions')
        resnet_json.replace(output)
        print(f'Retained output verified: {output}\nSHA-256 {measured}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, help='Official test image folder. Omit to use original prepared crops.')
    p.add_argument('--output', type=Path, default=Path('retained_v16_resnet18.json'))
    cfg = p.parse_args()
    pairs = read_pairs(cfg.input) if cfg.input else None
    if pairs is not None and not released_inputs(pairs):
        p.error('These files differ from the official release. Use predict.py for new images.')
    reproduce(pairs, cfg.output)
