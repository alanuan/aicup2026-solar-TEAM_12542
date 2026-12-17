"""Materialize group-held-out panel proposals, training crops and the exact V13 test shortlist."""
import gzip
import json
import shutil
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ASSETS = HERE / 'assets'
sys.path.insert(0, str(ROOT / 'dual_defect_v13'))
from experiment import common, dataset, read, old, revise, registrations, thermal_links
from next_step import add_texture
from study import combine
from anomaly import quad_of

LIMITS = json.loads((ROOT / 'dual_defect_v13/submission_cutoff_check.json').read_text())
LABEL = {'EO': 'crack', 'IR': 'hotspot'}


def annotated_samples(shapes, frame, mod):
    positive = [i for i, s in enumerate(shapes) if s['label'] == LABEL[mod]]
    negative = [i for i, s in enumerate(shapes) if s['label'] == 'solar_panel']
    seed = int(frame.split('_')[-1]) + (100000 if mod == 'IR' else 0)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(negative, min(5, len(negative)), replace=False).tolist()
    return positive + chosen


def frame_lut(gray, image):
    sample = gray[::3, ::3]
    valid = image[::3, ::3].max(axis=2) > 12
    counts = np.bincount(sample[valid], minlength=256)
    midrank = (np.cumsum(counts) - .5 * counts) / max(1, counts.sum())
    return np.rint(255 * midrank).astype('uint8')


def warp(image, polygon):
    # Keep cyclic ordering even for diagonally rotated or clipped modules.
    p = np.float32(polygon)
    quad = quad_of(p)
    if len(np.unique(quad, axis=0)) != 4 or abs(cv2.contourArea(quad)) < 1:
        quad = cv2.boxPoints(cv2.minAreaRect(p))
    center = quad.mean(0)
    quad = quad[np.argsort(np.arctan2(quad[:, 1] - center[1], quad[:, 0] - center[0]))]
    start = np.argmin(quad.sum(1))
    quad = np.roll(quad, -start, axis=0)
    if np.linalg.norm(quad[1] - quad[0]) > np.linalg.norm(quad[3] - quad[0]):
        quad = np.roll(quad, -1, axis=0)
    target = np.float32([[0, 0], [153, 0], [153, 237], [0, 237]])
    matrix = cv2.getPerspectiveTransform(quad, target)
    tile = cv2.warpPerspective(image, matrix, (154, 238), borderMode=cv2.BORDER_REPLICATE)
    return np.ascontiguousarray(tile[7:-7, 7:-7])  # 224 x 140


def build():
    groups = common.groups()
    data, records = dataset()  # V13 branch for the 200 test pairs with a different IR camera.
    votes = read(ROOT / 'dual_defect_v12/aligned_votes.json.gz')
    baseline_path = ROOT.parent / 'submission_v13_dual_defect.json'
    baseline = json.loads(baseline_path.read_bytes())
    site = {'site': json.loads((ROOT / 'model_v3/output/scene_match_test.json').read_bytes())}
    # A crop used as both an annotated IR diagnostic and a fit sample is encoded once;
    # group splitting for the fit is enforced later.
    pending = defaultdict(dict)
    samples = []
    truth = {}
    panels = []
    def crop(split, mod, frame, kind, index, poly):
        batch = pending[split, mod, frame]
        key = (kind, index)
        if key not in batch:
            batch[key] = (len(panels), poly)
            panels.append(dict(mod=mod, frame=frame, group=groups[frame] if split == 'train' else 'test'))
        return batch[key][0]

    tables = defaultdict(list)
    def add(table, mod, frame, index, poly, margin, *, kind, single_reason=None, paired_reason=None):
        split = 'test' if table.endswith('_test') else 'train'
        row = dict(image=crop(split, mod, frame, kind, index, poly), k=int(index),
                   margin=float(margin), poly=poly)
        if single_reason is not None:
            row.update(reason=single_reason, paired_reason=paired_reason)
        tables[table].append(row)

    shapes = {}
    for mod in LABEL:
        truth[mod] = {}
        for frame in sorted(groups):
            items = common.load_shapes(mod, frame)
            shapes[mod, frame] = items
            truth[mod][frame] = [s['points'] for s in items if s['label'] == LABEL[mod]]
            for k in annotated_samples(items, frame, mod):
                ix = crop('train', mod, frame, 'gt', k, items[k]['points'])
                samples.append([ix, int(items[k]['label'] == LABEL[mod])])

    # Reconstruct the V13 EO score before frame selection for every held-out polygon.
    frames = json.loads((ROOT / 'crack_7b_ab/assets/frames.json').read_bytes())
    links = json.loads((ROOT / 'crack_7b_ab/assets/links.json').read_bytes())
    eo = [dict(r, frame=f['frame']) for f in frames for r in f['rows']]
    signal = .5 * (combine.lg(np.array([r['cnn'] for r in eo])) +
                   combine.lg(np.array([r['old_vlm'] for r in eo])))
    by = defaultdict(list)
    for i, r in enumerate(eo):
        by[r['frame']].append(i)
    for ix in by.values():
        if len(ix) >= 2:
            signal[ix] -= .5 * np.median(signal[ix])
    signal += np.array([r['bonus'] for r in eo])
    for r, val in zip(eo, revise(eo, signal, links)):
        add('EO_pred', 'EO', r['frame'], r['k'], r['poly'], val - LIMITS['EO']['v13']['cutoff'], kind='proposal')

    # Exact V13 IR logits on held-out annotation crops; localization is checked separately.
    rows, X = data['IR', 'train']
    rows = [dict(r, poly=shapes['IR', r['frame']][r['k']]['points']) for r in rows]
    flights = [v for v in registrations('train', None) if groups[v[0]] == groups[v[1]]]
    smooth = revise(rows, old.adjusted('IR', rows, X[:, 0], votes), thermal_links(rows, flights))
    for r, val in zip(rows, smooth):
        add('IR_annot', 'IR', r['frame'], r['k'], r['poly'], val - LIMITS['IR']['v13']['cutoff'], kind='gt')

    # Actual IR detected outlines from the independent V2 group-held-out detector.
    with gzip.open(ROOT / 'hotspot_review/expert_scores.json.gz', 'rt') as handle:
        expert = json.load(handle)['train']
    for f, proposals in expert.items():
        valid = [k for k, (_, p, err) in enumerate(proposals) if p >= .06 and err <= .91]
        for k in sorted(valid, key=lambda k: -proposals[k][1])[:24]:
            poly, p, _ = proposals[k]
            margin = combine.lg(p) - combine.lg(.69)
            add('IR_pred', 'IR', f, k, poly, margin, kind='v2')

    # Test metadata is used only in the export stage. Detect any mismatch with the real V13 file.
    for mod in LABEL:
        rows, X = data[mod, 'test']
        signal = old.adjusted(mod, rows, X[:, 0], votes)
        if mod == 'EO':
            signal = add_texture(rows, signal, 'test')
        links = read(ROOT / 'dual_defect_v13' / (mod.lower() + '_test_links.json.gz'))
        score = revise(rows, signal, links)
        cutoff = LIMITS[mod]['v13']['cutoff']
        prev = old.ranked(rows, score, np.ones(len(rows), bool), old.BUDGET[mod], old.NEW_CAP[mod])
        keys = {(rows[i]['frame'], rows[i]['k']) for i in prev}
        expected = {(f, k) for f in records for k, o in enumerate(baseline[common.test_key(mod, f)])
                    if o['label'] == LABEL[mod]}
        if keys != expected:
            raise ValueError(f'{mod}: archived test branch differs from submitted V13')
        for r, val in zip(rows, score):
            f, k = r['frame'], r['k']
            poly = baseline[common.test_key(mod, f)][k]['points']
            family = old.decide.site_family(site, f, mod)
            plain = family or old.decide.UNIVERSAL[mod]
            paired = family or ('crack_conductive' if mod == 'EO' else 'hot_breakage')
            margin = float(val - cutoff)
            if margin == 0 and (f, k) not in keys:
                margin = -1e-10
            add(mod + '_test', mod, f, k, poly, margin, kind='proposal',
                single_reason=old.decide.REASONS[plain], paired_reason=old.decide.REASONS[paired])

    print('Rendering', len(panels), 'rectified panels', flush=True)
    tmp = ASSETS / 'crops.tmp'
    with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_STORED) as archive:
        for (split, mod, frame), batch in sorted(pending.items()):
            image = cv2.imread(common.image_path(split, mod, frame))
            if image is None:
                raise FileNotFoundError((split, mod, frame))
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            lut = frame_lut(gray, image)
            for ix, poly in batch.values():
                tile = warp(image, poly)
                luma = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
                ranked = lut[luma]
                # Relative brightness of the target within the unmasked part of its own photo.
                panels[ix]['light'] = np.round(np.quantile(ranked[::3, ::3], [.1, .5, .9, .99]) / 255., 4).tolist()
                if mod == 'IR':
                    tile = ranked
                ok, encoded = cv2.imencode('.jpg', tile, [cv2.IMWRITE_JPEG_QUALITY, 94])
                if not ok:
                    raise RuntimeError(f'Failed to encode {frame}')
                archive.writestr(f'{ix}.jpg', encoded.tobytes())
    tmp.replace(ASSETS / 'crops.zip')
    with gzip.open(ASSETS / 'v13.json.gz', 'wb') as out, baseline_path.open('rb') as source:
        shutil.copyfileobj(source, out)
    manifest = dict(groups=groups, panels=panels, samples=samples, truth=truth, tables=tables,
                    corr={f: [int(k) for k in r['corr']] for f, r in records.items()})
    temp = ASSETS / 'manifest.tmp'
    with gzip.open(temp, 'wt', encoding='utf-8') as stream:
        json.dump(manifest, stream, separators=(',', ':'), allow_nan=False, ensure_ascii=False)
    temp.replace(ASSETS / 'manifest.json.gz')
    print({name: len(rows) for name, rows in tables.items()}, flush=True)


if __name__ == '__main__':
    cv2.setNumThreads(1)
    build()
