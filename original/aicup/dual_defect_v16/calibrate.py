"""Fit a single bounded gain per modality using only reference flights."""
from functools import lru_cache

import numpy as np

from metric import match_pairs


@lru_cache(maxsize=8)
def row_labels(table):
    if table.name == 'IR_annot':
        return np.asarray(table.positive, dtype=np.float32)
    labels = np.zeros(len(table.rows), dtype=np.float32)
    for group, ix in table.by_group.items():
        for i in ix:
            gt = table.gt_by_group[group][table.frames[i]]
            labels[i] = bool(match_pairs(gt, [table.polygons[i]]))
    return labels


def learn_gain(tables, neighbors, groups):
    # Fix the V13 intercept. Learn how far to move it when two reference-set
    # sizes support the same class, equally weighting positive and negative
    # examples per flight. The single coefficient is shared by both camera views.
    gains = np.linspace(0., 4., 17)
    cost = np.zeros(len(gains))
    terms = 0
    for table in tables:
        y = row_labels(table)
        full = neighbors[table.name]['neighbors']
        stable = neighbors[table.name]['stable_neighbors']
        multiplier = 1. if table.mod == 'EO' else .7
        for g in sorted(groups):
            ix = np.asarray(table.by_group[g], dtype=int)
            # Easy high-confidence base decisions need little calibration.
            ix = ix[np.abs(table.margin[ix]) < 8]
            for target in [0, 1]:
                subset = ix[y[ix] == target]
                if not len(subset):
                    continue
                for j, gain in enumerate(gains):
                    evidence = np.clip(full[subset] + gain*stable[subset], -7., 7.)
                    logit = table.margin[subset, None] + multiplier*evidence
                    cost[j] += np.logaddexp(0., (1.-2*target)*logit).mean()
                terms += 1
    objective = cost / max(1, terms) + .003 * gains**2
    return float(gains[np.argmin(objective)])
