"""Module-level anomaly classifier (crack for EO, hotspot for IR) on top of anomaly.py features.

Leave-one-group-out evaluation on the training GT modules. Positives come from very few physical
modules, so groups are re-weighted to contribute equally and the model is kept small.
"""
import json
import os
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import common


def load(path=None):
    d = np.load(path or os.path.join(common.OUT, "feat_train_gt.npz"), allow_pickle=True)
    return d


def weights(y, g):
    w = np.ones(len(y), np.float64)
    for grp in np.unique(g):
        for lab in (0, 1):
            m = (g == grp) & (y == lab)
            if m.any():
                w[m] = 1.0 / m.sum()
    # normalise: negatives and positives each sum to 1 overall
    for lab in (0, 1):
        m = y == lab
        if m.any():
            w[m] /= w[m].sum()
    return w * len(y)


class SeedBag:
    """Average of several deterministic GBMs (different seeds) for stable probabilities."""

    def __init__(self, models):
        self.models = models

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models], axis=0)


def make_model(kind, seed=0):
    if kind == "gbm":
        # early_stopping=False: with >10k rows sklearn would otherwise hold out a random split,
        # which made results change from run to run
        return HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05, min_samples_leaf=40,
                                              l2_regularization=1.0, early_stopping=False, random_state=seed)
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))


def fit(X, y, g, kind, seeds=1):
    w = weights(y, g)
    if kind == "gbm":
        ms = []
        for sd in range(seeds):
            m = make_model(kind, sd)
            m.fit(X, y, sample_weight=w)
            ms.append(m)
        return SeedBag(ms)
    m = make_model(kind)
    m.fit(X, y, logisticregression__sample_weight=w)
    return m


def best_f1(y, p):
    order = np.argsort(-p)
    tp = np.cumsum(y[order]); k = np.arange(1, len(y) + 1)
    prec = tp / k; rec = tp / max(y.sum(), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    i = f1.argmax()
    return f1[i], p[order[i]]


def logo(mod, kind, cols=None):
    d = load()
    X, y, g = d[mod + "_X"], d[mod + "_y"], d[mod + "_g"]
    if cols is not None:
        X = X[:, cols]
    oof = np.zeros(len(y))
    for grp in np.unique(g):
        te = g == grp
        m = fit(X[~te], y[~te], g[~te], kind)
        oof[te] = m.predict_proba(X[te])[:, 1]
    print("== %s %s  pooled AUC %.3f AP %.3f" % (mod, kind, roc_auc_score(y, oof), average_precision_score(y, oof)))
    for grp in np.unique(g):
        te = g == grp
        if y[te].sum() == 0:
            fp = (oof[te] > 0.5).sum()
            print("   %s  no positives, n=%d, predicted>0.5: %d" % (grp, te.sum(), fp))
            continue
        f1, thr = best_f1(y[te], oof[te])
        pr = oof[te] > 0.5
        tp = (pr & (y[te] == 1)).sum()
        print("   %s  pos %d/%d  AUC %.3f  AP %.3f  bestF1 %.3f   @0.5: tp %d fp %d fn %d" % (
            grp, y[te].sum(), te.sum(), roc_auc_score(y[te], oof[te]), average_precision_score(y[te], oof[te]), f1,
            tp, pr.sum() - tp, y[te].sum() - tp))
    pr = oof > 0.5
    tp = (pr & (y == 1)).sum()
    P = tp / max(pr.sum(), 1); R = tp / y.sum()
    print("   pooled @0.5: P %.3f R %.3f F1 %.3f" % (P, R, 2 * P * R / max(P + R, 1e-9)))
    return oof


if __name__ == "__main__":
    for mod in ("IR", "EO"):
        for kind in ("logreg", "gbm"):
            logo(mod, kind)
