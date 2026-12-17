"""Review RGB crack predictions across registered views of the same module."""
import argparse
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from scipy.special import expit

from images import mv
from precision import attach
from validate import load_links
from evaluate import decisions
from submission import export
from verifier import predict_with_support


def selected_keys(frames, field):
    return {(f['frame'], r['k']) for f in frames for r in decisions(f, field, .5)}


def review(frames, links, scores, single_source_frames):
    attach(frames, *links)
    anchors = selected_keys(frames, 'reviewed')
    rows = {}
    for frame in frames:
        fid = frame['frame']
        candidates = frame['rows']
        # If even low-ranked panels look anomalous, discount the shared texture.
        appearances = [scores[fid, r['k']][0] for r in candidates]
        offset = max(0., np.quantile(appearances, .25)) if len(appearances) >= 2 else 0.
        for row in candidates:
            key = (fid, row['k'])
            rows[key] = row
            row['v8'] = row['reviewed']
            row['base'] = row['score']
            appearance, relative = scores[key]
            # A head trained on cracks from just one shoot can learn that shoot's appearance.
            adjustment = (appearance + relative) / 2 if fid in single_source_frames else appearance - offset
            row['score'] = float(expit(mv.study.logit(row['base']) + np.clip(adjustment, -4., 4.)))

    attach(frames, *links)
    detections = selected_keys(frames, 'reviewed')
    absences = defaultdict(set)
    for frame, index, other in links[2]:
        absences[frame, index].add(other)

    for track in mv.tracks(rows, links[1]):
        photos = {key[0] for key in track}
        votes = detections.intersection(track)
        original_votes = anchors.intersection(track)
        # Require repeated observations and agreement of both appearance heads for a veto.
        rejected = len(track) >= 2 and all(
            median(scores[key][head] for key in track) <= -1. for head in (0, 1)
        )
        for key in track:
            row = rows[key]
            confidence = row['reviewed']
            yes = len(votes) - int(key in votes)
            no = len(track) - 1 - yes + len(absences[key] - photos)
            if yes >= 3 and yes >= 2 * no and len(original_votes) > int(key in original_votes):
                confidence = max(confidence, .5 + .25 * row['score'])
            appearance, relative = scores[key]
            evidence = mv.study.logit(row['base']) + min(4., appearance)
            if min(appearance, relative) >= 1. and row['vlm'] >= .5 and evidence >= math.log(9):
                confidence = max(confidence, .501)
            row['consensus'] = 0. if rejected else confidence
            row['score'] = row['base']


if __name__ == '__main__':
    desktop = mv.ROOT.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=desktop/'submission_v8_crack_precision.json')
    parser.add_argument('--out', type=Path, default=desktop/'submission_v9_crack_consensus.json')
    args = parser.parse_args()
    frames = mv.load_frames('test')
    review(frames, load_links('test'), *predict_with_support('test'))
    export(args.base, args.out, frames=frames, before_field='v8', before_threshold=.5,
           after_field='consensus')
