"""Combine model_v3 scores with VLM scores (stacker learned on group-held-out predictions)."""
import json, os, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import classifier, common

R = os.path.join(common.HERE, 'vlm_results', 'results')
META = os.path.join(common.HERE, 'vlm_pack', 'meta.jsonl')
FOLDS4 = [("G01", "G05", "G09"), ("G02", "G06", "G10"), ("G03", "G07", "G11"), ("G04", "G08", "G12")]
lg = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))


def read(path):
    return {d['id']: d['p'] for d in map(json.loads, open(path)) if d}


def ours_oof():
    """Group-held-out model_v3 probability per (mod, frame, k): EO = defect CNN, IR = GBM+CNN stack."""
    d = classifier.load(); out = {}
    for mod in ('EO', 'IR'):
        oc = np.load(os.path.join(common.OUT, 'defect_oof_%s.npz' % mod), allow_pickle=True)
        if mod == 'EO':
            p = oc['p']
        else:
            oofg = np.load(os.path.join(common.OUT, 'oof4_gbm_IR.npy'))
            row = {(f, int(k)): i for i, (f, k) in enumerate(zip(d['IR_f'], d['IR_k']))}
            idx = np.array([row[(f, int(k))] for f, k in zip(oc['frame'], oc['k'])])
            Z = np.stack([lg(oofg[idx]), lg(oc['p'])], 1); y, g = oc['y'], oc['group']; p = np.zeros(len(y))
            for f in FOLDS4:
                te = np.isin(g, f)
                p[te] = LogisticRegression().fit(Z[~te], y[~te], sample_weight=classifier.weights(y[~te], g[~te])).predict_proba(Z[te])[:, 1]
        for f, k, pp in zip(oc['frame'], oc['k'], p):
            out[(mod, str(f), int(k))] = float(pp)
    return out


def table():
    meta = [json.loads(l) for l in open(META)]
    vlm = {**read(os.path.join(R, 'foldA_heldout.jsonl')), **read(os.path.join(R, 'foldB_heldout.jsonl'))}
    ours = ours_oof()
    rows = []
    for m in meta:
        if m['split'] != 'train' or m['kind'] == 'synthetic' or m['id'] not in vlm:
            continue
        key = (m['mod'], m['frame'], m['k'])
        if key not in ours:
            continue
        rows.append((m['mod'], m['group'], m['kind'], m['label'], ours[key], vlm[m['id']]))
    return rows


def fit_stack(rows, mod):
    r = [x for x in rows if x[0] == mod]
    X = np.array([[lg(x[4]), lg(x[5])] for x in r]); y = np.array([x[3] for x in r]); g = np.array([x[1] for x in r])
    return LogisticRegression(C=1.0).fit(X, y, sample_weight=classifier.weights(y, g))


def evaluate(rows):
    for mod in ('EO', 'IR'):
        r = [x for x in rows if x[0] == mod]
        X = np.array([[lg(x[4]), lg(x[5])] for x in r]); y = np.array([x[3] for x in r]); g = np.array([x[1] for x in r])
        kind = np.array([x[2] for x in r])
        comb = np.zeros(len(y))
        for grp in np.unique(g):  # stacker evaluated leave-one-group-out
            te = g == grp
            if len(np.unique(y[~te])) < 2:
                continue
            comb[te] = LogisticRegression().fit(X[~te], y[~te], sample_weight=classifier.weights(y[~te], g[~te])).decision_function(X[te])
        print('==', mod, 'n=%d pos=%d' % (len(y), y.sum()))
        for name, s in (('ours', X[:, 0]), ('vlm', X[:, 1]), ('combined', comb)):
            hard = (kind == 'real') | (kind == 'hard')
            line = '  %-9s AUC %.3f AP %.3f | real vs hard: AUC %.3f AP %.3f |' % (name, roc_auc_score(y, s), average_precision_score(y, s), roc_auc_score(y[hard], s[hard]), average_precision_score(y[hard], s[hard]))
            for grp in sorted(set(g[y == 1])):
                m = g == grp
                line += ' %s %.3f' % (grp, average_precision_score(y[m], s[m]))
            print(line)
        st = fit_stack(rows, mod)
        print('  stack weights (ours, vlm):', st.coef_.round(3), st.intercept_.round(3))


if __name__ == '__main__':
    evaluate(table())
