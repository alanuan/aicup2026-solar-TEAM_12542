"""
Step 1 on the complete official test set (696 pairs): the main model v16, recomputed from the photos.

reproduce.py runs the historical code and stops unless every intermediate file is byte-identical to the
one made on the development Mac. On other computers (Kaggle / Colab / Windows, x86 and ARM) the V13 boundary refit
(dual_defect_v13, OpenCV + numpy) gives slightly different floating-point coordinates for 78 EO crack polygons:
77 differ by less than 1e-6 px and one (test_529 EO #30) by 0.67 px. Every label and every reason sentence is the same.
The 4,457 module crops (perspective warp, OpenCV) also differ slightly: on x86 the mean pixel difference is about 0.03 of
255 (largest 6) and 4,442 of the 4,457 brightness summaries ('light') are identical (largest difference 0.0078).

This script runs the same code in the same order. It changes only those checks:
  * rebuilt V13 is compared with the released V13 and the differences are printed (instead of stopping);
  * the crops are cut from the photos; their brightness summaries are compared with the packaged table (instead of
    stopping at the first difference);
  * evaluate_v16.export accepts a V13 polygon that matches the stored proposal within 1 px (instead of exactly);
  * the result is compared with the released v16 and the differences are printed.
The check on the input photos (SHA-256 of all 1,392 images) is kept unchanged.
The backbone choice (ResNet-18 for EO and IR) is the archived comparison (results/report.json); it is computed
from archived validation scores, not from the test photos, so it is read, not recomputed.

Usage (Linux / macOS / Colab, inside v16_pipeline):  python step1_v16.py --input <official test set> --output v16.json
"""
import argparse, gzip, json, shutil, subprocess, sys, tempfile
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from io_utils import ROOT, PROJECT, MODS, digest, read_pairs, released_inputs   # also puts dual_defect_v16 on sys.path

RELEASED_V13 = ROOT / 'original/submission_v13_dual_defect.json'
RELEASED_V16 = ROOT / 'results/retained_v16_resnet18.json'


def compare(new_file, ref_file, name):
    """Print how a recomputed submission differs from the released one: labels, reasons, polygon coordinates."""
    A = json.loads(Path(new_file).read_text(encoding='utf-8')); B = json.loads(Path(ref_file).read_text(encoding='utf-8'))
    if list(A) != list(B) or any(len(A[k]) != len(B[k]) for k in B):
        print(f'{name}: different images or polygon counts', flush=True); return False
    other = moved = 0; worst = 0.0
    for k in B:
        for a, b in zip(A[k], B[k]):
            if {x: y for x, y in a.items() if x != 'points'} != {x: y for x, y in b.items() if x != 'points'}: other += 1
            if a['points'] != b['points']:
                moved += 1
                if len(a['points']) != len(b['points']): worst = float('inf'); continue
                worst = max([worst] + [max(abs(p[0] - q[0]), abs(p[1] - q[1])) for p, q in zip(a['points'], b['points'])])
    same = digest(new_file) == digest(ref_file)
    if other:
        ch = Counter((k.split('/')[1], b['label'], a['label']) for k in B for a, b in zip(A[k], B[k]) if a['label'] != b['label'])
        print(f'{name}: label changes (modality, released -> new): {dict(ch)}', flush=True)
    print(f'{name}: byte-identical={same}; objects with a different label/reason: {other}; '
          f'polygons with different coordinates: {moved} (largest difference {worst:.6g} px)', flush=True)
    return other == 0


def rebuild_v13(lookup_file, output):
    """Copy of rebuild_v13.rebuild without the final byte-identity check (runs in its own process)."""
    sys.path.insert(0, str(PROJECT / 'dual_defect_v13'))
    import export as v13
    lookup = json.loads(Path(lookup_file).read_text())
    previous_path = v13.common.image_path
    v13.common.image_path = lambda split, mod, frame: lookup[frame][mod] if split == 'test' else previous_path(split, mod, frame)
    with tempfile.TemporaryDirectory() as folder:
        workspace = Path(folder); project = workspace / 'aicup'; project.mkdir()
        for name in ('dual_defect_v12', 'author-kit_1012'):
            (project / name).symlink_to(PROJECT / name, target_is_directory=True)
        (workspace / 'submission_v12_dual_defect.json').symlink_to(ROOT / 'original/submission_v12_dual_defect.json')
        area = project / 'dual_defect_v13'
        shutil.copytree(PROJECT / 'dual_defect_v13', area)
        v13.ROOT = project; v13.HERE = area
        v13.main()
        shutil.copyfile(workspace / 'submission_v13_dual_defect.json', output)


def tolerant_make_crops(pairs, assets):
    """Copy of reproduce.make_crops; differences from the archived crops are counted and printed instead of raising."""
    import zipfile
    import cv2, numpy as np
    from encoder import manifest
    from io_utils import V16
    from panel_crop import image_lut, crop_bytes
    data = manifest()
    table = defaultdict(dict)
    for mod in MODS:
        for row in data['tables'][mod + '_test']:
            idx = row['image']
            table[mod, data['panels'][idx]['frame']][idx] = row['poly']
    file_by_frame = {(m, p.path(m).stem): p.path(m) for p in pairs for m in MODS}
    n = light_same = 0; light_max = 0.0
    with zipfile.ZipFile(assets / 'crops.zip', 'w', compression=zipfile.ZIP_STORED) as archive:
        for (mod, frame), records in sorted(table.items()):
            path = file_by_frame[mod, frame]
            image = cv2.imread(str(path))
            if image is None:
                raise FileNotFoundError(path)
            lut = image_lut(image)
            for idx, poly in records.items():
                encoded, light = crop_bytes(image, poly, mod, lut)
                ref = np.asarray(data['panels'][idx]['light'])
                n += 1; light_same += bool(np.array_equal(light, ref)); light_max = max(light_max, float(np.abs(light - ref).max()))
                archive.writestr(f'{idx}.jpg', encoded.tobytes())
    print(f'Rendered {n} review crops from {len(table)} original images; brightness summaries identical to the packaged table: '
          f'{light_same}/{n} (largest difference {light_max:.4g}).', flush=True)


def close_points(p, q, tol=1.0):
    return len(p) == len(q) and all(abs(a[0] - b[0]) <= tol and abs(a[1] - b[1]) <= tol for a, b in zip(p, q))


def tolerant_export(data, logits, policies, output):
    """Copy of evaluate_v16.export; the only change is close_points(...) instead of orig['points'] != row['poly']."""
    import evaluate_v16 as E
    with gzip.open(E.ASSETS / 'v13.json.gz', 'rt', encoding='utf-8') as stream:
        base = json.load(stream)
    old, selected, keyed, changed = {}, {}, {}, {}
    for mod in E.CLASSES:
        table = E.Table(data, mod + '_test')
        def keys(indices):
            return {(table.frames[i], table.rows[i]['k']) for i in indices}
        keyed[mod] = {(f, r['k']): r for f, r in zip(table.frames, table.rows)}
        old[mod] = keys(table.pick('test', None, E.DEFAULT))
        expected = {(f, k) for f in data['corr'] for k, item in enumerate(base[f'test/{mod}/image/{f}.jpg'])
                    if item['label'] == E.CLASSES[mod]}
        if old[mod] != expected:
            raise ValueError(f'{mod}: test replay differs from V13')
        source = E.evidence_source(policies[mod])
        selected[mod] = keys(table.pick('test', logits[mod][source].mean(1), policies[mod]))
        changed[mod] = dict(before=len(expected), after=len(selected[mod]),
                            added=len(selected[mod] - expected), removed=len(expected - selected[mod]))
    linked_eo = {(f, data['corr'][f][k]) for f, k in selected['IR'] if data['corr'][f][k] >= 0}
    for mod in E.CLASSES:
        for f, k in old[mod] ^ selected[mod]:
            key = f'test/{mod}/image/{f}.jpg'
            row = keyed[mod][f, k]
            orig = base[key][k]
            if not close_points(orig['points'], row['poly']):
                raise ValueError(f'Mismatched proposal {key}/{k}')
            if (f, k) in selected[mod]:
                mate = (f, k) in linked_eo if mod == 'EO' else (f, data['corr'][f][k]) in selected['EO']
                orig.update(label=E.CLASSES[mod], reason=row['paired_reason'] if mate else row['reason'])
            else:
                orig['label'] = 'solar_panel'
                orig.pop('reason', None)
    if len(base) != 1392:
        raise ValueError('Incomplete test set')
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=output.parent, delete=False) as stream:
        tmp = Path(stream.name)
        json.dump(base, stream, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    try:
        subprocess.run([sys.executable, str(E.ASSETS / 'make_submission.py'), '--check', str(tmp),
                        '--test-images', str(E.ASSETS / 'test_images.csv')], check=True)
        tmp.replace(output)
    finally:
        tmp.unlink(missing_ok=True)
    return changed


def step1(pairs, output):
    import predict_local, evaluate_v16
    from io_utils import V16
    output = Path(output).resolve(); output.parent.mkdir(parents=True, exist_ok=True)
    report = json.loads((ROOT / 'results/report.json').read_text())
    print('backbones (archived comparison):', report['selected_backbones'], report['selected_policies'], flush=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        temp = Path(folder); assets = temp / 'assets'; assets.mkdir()
        for name in ('manifest.json.gz', 'test_images.csv', 'make_submission.py'):
            (assets / name).symlink_to(V16 / 'assets' / name)
        lookup = defaultdict(dict)
        for pair in pairs:
            for mod in MODS:
                lookup[pair.path(mod).stem][mod] = str(pair.path(mod))
        mapping = temp / 'images.json'; mapping.write_text(json.dumps(lookup))
        v13_file = temp / 'submission_v13.json'
        subprocess.run([sys.executable, str(Path(__file__).resolve()), '--rebuild-v13', str(mapping), str(v13_file)], check=True)
        compare(v13_file, RELEASED_V13, 'V13 rebuilt from the photos vs released V13')
        with v13_file.open('rb') as source, gzip.open(assets / 'v13.json.gz', 'wb') as dest:
            shutil.copyfileobj(source, dest)
        tolerant_make_crops(pairs, assets)
        predict_local.ASSETS = assets; evaluate_v16.ASSETS = assets
        predict_local.export = tolerant_export
        predict_local.predict(output)                          # ResNet-18 features, neighbour votes, export
    compare(output, RELEASED_V16, 'v16 recomputed from the photos vs released v16')


if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == '--rebuild-v13':
        rebuild_v13(Path(sys.argv[2]), Path(sys.argv[3])); sys.exit()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input', required=True, type=Path); ap.add_argument('--output', required=True, type=Path)
    a = ap.parse_args()
    pairs = read_pairs(a.input)
    if not released_inputs(pairs):
        raise SystemExit('Not the complete official test set: use predict.py (new-image inference) instead.')
    step1(pairs, a.output)
