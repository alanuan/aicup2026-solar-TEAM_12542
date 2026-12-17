"""Replay the fixed policy, compare it with the archived unseen-site branch, and export V12."""
from collections import defaultdict
from pathlib import Path
import gzip
import json
import subprocess
import sys
import tempfile

import numpy as np
from study import CAP, HERE, MODEL, ROOT, combine, common, dataset, decide, metrics, ranked
import metric

BUDGET = {'EO': 85, 'IR': 909}
NEW_CAP = {'EO': 2, 'IR': 8}
LABEL = {'EO': 'crack', 'IR': 'hotspot'}


def adjusted(mod, rows, base, votes):
    score = base.copy()
    if mod == 'EO':
        frames = defaultdict(list)
        for i, r in enumerate(rows):
            frames[r['frame']].append(i)
        for indices in frames.values():
            if len(indices) >= 2:
                score[indices] -= 0.5 * np.median(base[indices])
    # Only positive corroboration. Missing matches and weak V2 detections receive
    # the same neutral contribution, including in the unfamiliar camera domain.
    v = np.array([0.5 if votes[r['id']] is None else votes[r['id']] for r in rows])
    return score + np.clip(combine.lg(v), 0, 3)


def proposals_check(votes):
    with gzip.open(ROOT / 'crack_gpu_results/scores.json.gz', 'rt') as handle:
        frames = json.load(handle)['predicted_fused']['frames']
    rows = []
    truth = {}
    for f in frames:
        k = f['frame']
        truth[k] = [s for s in common.load_shapes('EO', k) if s['label'] == 'crack']
        for r in f['rows']:
            rows.append(dict(r, frame=k, id=f"proposal_{k}_{r['k']}"))
    base = np.array([(combine.lg(r['cnn']) + combine.lg(r['vlm']))/2 for r in rows])
    new = adjusted('EO', rows, base, votes)
    report = {}
    budget = sum(len(v) for v in truth.values())
    for name, score, cap in [('baseline', base, 1), ('v12', new, NEW_CAP['EO'])]:
        pred = defaultdict(list)
        for i in ranked(rows, score, np.ones(len(rows), bool), budget, cap):
            r = rows[i]
            pred[r['frame']].append({'label': 'crack', 'points': r['poly']})
        result = metric.score(truth, pred)
        tp = len(result['matches'])
        ng, npred, _, _ = result['sums']['crack']
        report[name] = dict(frames=len(frames), TP=tp, FP=npred-tp, FN=ng-tp,
                            TIoU=result['classes']['crack'])
    return report


def make_submission(recs, keep):
    desktop = ROOT.parent
    base_path = desktop / 'submission_v11_hotspot_consensus.json'
    out_path = desktop / 'submission_v12_dual_defect.json'
    sub = json.loads(base_path.read_bytes())
    sites = {'site': json.loads((MODEL / 'output/scene_match_test.json').read_bytes())}
    for f, rec in recs.items():
        linked = {int(k) for i, k in enumerate(rec['corr']) if k >= 0 and (f, i) in keep['IR']}
        for mod in CAP:
            objects = sub[common.test_key(mod, f)]
            assert [s['points'] for s in objects] == rec[mod]['polys']
            for k, obj in enumerate(objects):
                if (f, k) not in keep[mod]:
                    obj.update(label='solar_panel')
                    obj.pop('reason', None)
                elif obj['label'] != LABEL[mod]:
                    family = decide.site_family(sites, f, mod)
                    if family is None:
                        family = decide.UNIVERSAL[mod]
                        if mod == 'EO' and k in linked:
                            family = 'crack_conductive'
                        if mod == 'IR' and (f, rec['corr'][k]) in keep['EO']:
                            family = 'hot_breakage'
                    obj.update(label=LABEL[mod], reason=decide.REASONS[family])
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=desktop, delete=False) as handle:
        temp = Path(handle.name)
        json.dump(sub, handle, allow_nan=False, ensure_ascii=False, separators=(',', ':'))
    try:
        kit = ROOT / 'author-kit_1012'
        subprocess.run([sys.executable, str(kit / 'make_submission.py'), '--check', str(temp),
                        '--test-images', str(kit / 'test_images.csv')], check=True)
        temp.replace(out_path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    data, recs = dataset()
    with gzip.open(HERE / 'aligned_votes.json.gz', 'rt') as handle:
        votes = json.load(handle)
    sub = json.loads((ROOT.parent / 'submission_v11_hotspot_consensus.json').read_bytes())
    report = {'new_site_frames': len(recs), 'candidate_classification': {},
              'crack_predicted_polygons': proposals_check(votes), 'swaps': {}}
    keep = {}
    for mod in CAP:
        rows, X = data[mod, 'train']
        base = X[:, 0]
        new = adjusted(mod, rows, base, votes)
        y = np.asarray([r['label'] for r in rows])
        g = np.asarray([r['group'] for r in rows])
        masks = {'all': np.ones(len(y), bool)}
        for group in np.unique(g[y == 1]):
            masks[group] = g == group
        if mod == 'IR':
            masks['recolored'] = np.array([r['recolor'] for r in rows])
        report['candidate_classification'][mod] = {
            scope: {name: metrics(rows, y, score, mask, cap) for name, score, cap in
                    [('baseline', base, CAP[mod]), ('v12', new, NEW_CAP[mod])]}
            for scope, mask in masks.items()
        }
        rows, X = data[mod, 'test']
        base = X[:, 0]
        new = adjusted(mod, rows, base, votes)
        def pick(score, cap):
            idx = ranked(rows, score, np.ones(len(rows), bool), BUDGET[mod], cap)
            return {(rows[i]['frame'], rows[i]['k']) for i in idx}
        old = {(f, k) for f in recs for k, obj in enumerate(sub[common.test_key(mod, f)])
               if obj['label'] == LABEL[mod]}
        assert pick(base, CAP[mod]) == old
        keep[mod] = pick(new, NEW_CAP[mod])
        report['swaps'][mod] = dict(before=len(old), after=len(keep[mod]),
                                    promoted=len(keep[mod]-old), demoted=len(old-keep[mod]))
    make_submission(recs, keep)
    (HERE / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
