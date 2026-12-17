"""Derive the new-image head thresholds from group-held-out proposal scores."""
from collections import defaultdict
from itertools import groupby
import json
import numpy as np
from io_utils import ROOT, MODS
from encoder import manifest
from evaluate_v16 import Table
from metric import match_pairs

CAP = {'EO': 2, 'IR': 8}


def choose_cutoff(table, logits):
    per_frame = defaultdict(list)
    for index, frame in enumerate(table.frames):
        per_frame[frame].append(index)
    events = []
    for frame, indices in per_frame.items():
        ranked = sorted(indices, key=lambda i: -logits[i])[:CAP[table.mod]]
        group = next(g for g, truth in table.gt_by_group.items() if frame in truth)
        truth = table.gt_by_group[group][frame]
        predicted = []
        previous = 0
        for i in ranked:
            predicted.append(table.polygons[i])
            now = len(match_pairs(truth, predicted))
            events.append((float(logits[i]), now - previous))
            previous = now
    total_truth = sum(len(gt) for frames in table.gt_by_group.values() for gt in frames.values())
    best_f1, selected = -1., None
    positives = proposals = 0
    for cutoff, entries in groupby(sorted(events, reverse=True), key=lambda item: item[0]):
        block = list(entries)
        proposals += len(block)
        positives += sum(v for _, v in block)
        f1 = 2 * positives / (total_truth + proposals)
        if f1 > best_f1:
            best_f1 = f1
            selected = dict(min_logit=cutoff, cap=CAP[table.mod], matched=positives, proposed=proposals,
                            truth=total_truth, fit_instance_f1=f1, table=table.name)
    return selected


def calibrate_variant(data, scores_path):
    by_mod = {}
    with np.load(scores_path) as stored:
        for mod in MODS:
            tab = Table(data, mod+'_pred')
            ids = stored[mod+'_oof_ids']
            values = stored[mod+'_oof_logits'].mean(axis=1)
            lookup = dict(zip(ids.tolist(), values))
            logits = np.array([lookup[i] for i in tab.ids])
            if len(lookup) != len(ids) or not np.isfinite(logits).all():
                raise ValueError(f'Invalid held-out logits for {mod}')
            by_mod[mod] = choose_cutoff(tab, logits)
    return by_mod


def main():
    data = manifest()
    chosen = {variant: calibrate_variant(data, ROOT/'results'/variant/'panel_scores.npz')
              for variant in ('resnet18','dinov2_base','dinov2_large')}
    dest = ROOT/'weights/head_thresholds.json'
    dest.write_text(json.dumps(chosen, ensure_ascii=False, indent=2)+'\n')
    print(dest)


if __name__ == '__main__':
    main()
