"""Re-rank module candidates using archived group-held-out detector scores."""
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import RobustScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL = ROOT / 'model_v3'
sys.path[:0] = [str(MODEL / 'vlm'), str(MODEL)]
import combine
import common
import decide

FEATURES = {
    'EO': ['nn_top5', 'res_abs_mean', 'blob_pos_top', 'blob_neg_top'],
    'IR': ['hot_excess', 'res_pos_max', 'blob_pos_top', 'blob_pos_area'],
}
CAP = {'EO': 1, 'IR': 8}


def feature_row(mod, p, v, z, physical):
    signals = combine.lg(np.asarray([p, v, z]))
    base = signals[:2].mean() if mod == 'EO' else signals[:2].min()
    return [base, *signals, *physical]


def dataset():
    meta = [json.loads(line) for line in open(combine.META)]
    results = Path(combine.R)
    vlm = {}
    zero = {}
    for filename in ['foldA_heldout', 'foldB_heldout', 'full_test']:
        vlm.update(combine.read(results / (filename + '.jsonl')))
    for split in ['train', 'test']:
        zero.update(combine.read(results / ('zeroshot_' + split + '.jsonl')))
    ours = combine.ours_oof()
    gt = np.load(MODEL / 'output/feat_train_gt.npz')
    records = pickle.load(open(MODEL / 'output/cache_test.pkl', 'rb'))
    recs = {r['frame']: r for r in records if r['ir_color']}
    out = {}
    for mod in CAP:
        indices = [list(gt['names']).index(k) for k in FEATURES[mod]]
        feats = gt[mod + '_X'][:, indices]
        row = {(str(f), int(k)): i for i, (f, k) in enumerate(zip(gt[mod + '_f'], gt[mod + '_k']))}
        for split in ['train', 'test']:
            rows = []
            X = []
            for m in meta:
                if m['mod'] != mod or m['split'] != split or m.get('kind') == 'synthetic':
                    continue
                sid, f, k = m['id'], m['frame'], m['k']
                if split == 'test' and f not in recs:
                    continue
                if split == 'train':
                    p = ours.get((mod, f, k))
                    if p is None:
                        continue
                    physical = feats[row[f, k]]
                else:
                    p = m['ours_p']
                    assert list(recs[f]['names']) == list(gt['names'])
                    physical = recs[f][mod]['F'][k, indices]
                X.append(feature_row(mod, p, vlm[sid], zero[sid], physical))
                rows.append(m)
            out[(mod, split)] = rows, np.nan_to_num(np.asarray(X, float), nan=0.0)
    return out, recs


def ranked(rows, score, mask, budget, cap):
    seen = Counter()
    chosen = []
    for i in np.flatnonzero(mask)[np.argsort(-score[mask], kind='stable')]:
        f = rows[i]['frame']
        if seen[f] < cap:
            chosen.append(i)
            seen[f] += 1
            if len(chosen) == budget:
                break
    return chosen


def metrics(rows, y, score, mask, cap):
    budget = int(y[mask].sum())
    if budget == 0:
        return {'n': int(mask.sum()), 'positives': 0}
    selected = ranked(rows, score, mask, budget, cap)
    tp = int(y[selected].sum())
    return dict(n=int(mask.sum()), positives=budget, TP=tp, FP=len(selected)-tp,
                FN=budget-tp, AP=round(float(average_precision_score(y[mask], score[mask])), 6))


def learn(X, y, groups, query):
    # Each positive flight contributes equally. Also balance the classes so that
    # the large background-only flights do not dominate rare defect patterns.
    scaler = RobustScaler(quantile_range=(10, 90)).fit(X)
    transform = lambda a: np.clip(scaler.transform(a), -4, 4)
    model = LogisticRegression(C=0.15, max_iter=1000)
    model.fit(transform(X), y, sample_weight=combine.classifier.weights(y, groups))
    return model.decision_function(transform(query))


def evaluate(data):
    report = {}
    test_scores = {}
    for mod in CAP:
        rows, X = data[mod, 'train']
        _, test = data[mod, 'test']
        y = np.array([r['label'] for r in rows])
        g = np.array([r['group'] for r in rows])
        all_rows = np.ones(len(y), bool)
        masks = {'all': all_rows}
        for group in sorted(set(g[y == 1])):
            masks[group] = g == group
        if mod == 'IR':
            masks['recolored'] = np.array([r['recolor'] for r in rows])
        scores = {'baseline': X[:, 0]}
        for name, cols in [('fusion', slice(1, 4)), ('physical_fusion', slice(1, None))]:
            held = np.empty(len(y))
            for group in np.unique(g):
                mask = g == group
                held[mask] = learn(X[~mask, cols], y[~mask], g[~mask], X[mask, cols])
            scores[name] = held
            test_scores[mod, name] = learn(X[:, cols], y, g, test[:, cols])
        report[mod] = {name: {scope: metrics(rows, y, sc, mask, CAP[mod])
                              for scope, mask in masks.items()} for name, sc in scores.items()}
    return report, test_scores


if __name__ == '__main__':
    data, recs = dataset()
    report, test = evaluate(data)
    print(json.dumps(report, indent=2))
