"""Replay both crack verifiers on the same candidates and annotated RGB photos."""
import hashlib
import json
from collections import Counter

import numpy as np

from compare import load_scores, score_split
from consensus import review
from build_links import merge
from evaluate import evaluate, prepare
from images import HERE, mv
from validate import load_links, observation_subset
from verifier import predict_with_support
from visibility import collect


def compare_models(frames, geometry, links, scores, single_source):
    score_split(frames, links, scores)
    review(frames, links, scores, single_source)
    return {
        name: evaluate(frames, geometry, field, .5)
        for name, field in [('v8', 'v8'), ('previous', 'fused'), ('v9', 'consensus')]
    }


def sparse_sample(frames):
    def rank(frame):
        return hashlib.sha256(('v8-locked-sparse/' + frame['frame']).encode()).digest()

    names = {f['frame'] for f in sorted(frames, key=rank)[:len(frames)//4]}
    selected = [f for f in frames if f['frame'] in names]
    narrow = mv.build_links(selected, 'train', 4, neighbour_count=8)
    wide = merge(narrow, mv.build_links(selected, 'train', 4, neighbour_count=24))
    return selected, (narrow, wide, collect(selected, 'train', 4))


if __name__ == '__main__':
    frames = mv.load_frames('train')
    links = load_links('train')
    geometry = prepare(frames)
    groups = {f['frame']: f['group'] for f in frames}
    if any(groups[edge[0]] != groups[edge[2]] for edges in links for edge in edges):
        raise ValueError('Cross-group match in evaluation')
    scores, single_source = predict_with_support('train')
    previous_scores = load_scores('train')
    if scores.keys() != previous_scores.keys() or any(
        not np.allclose(value, previous_scores[key], atol=1e-5) for key, value in scores.items()
    ):
        raise ValueError('Previous visual verifier scores did not reproduce')

    runs = {}
    for name, partitions in [('all_views', 1), ('quarter_links', 4), ('single_view', 0)]:
        kept_links = observation_subset(frames, links, partitions, 0)
        runs[name] = compare_models(frames, geometry, kept_links, scores, single_source)
    previous = runs['all_views']['previous']['ALL']
    if (previous['tp'], previous['fp']) != (317, 31):
        raise ValueError('Previous crack measurements did not reproduce')
    runs['paired_folds'] = compare_models(frames, geometry, links, *predict_with_support('train', paired_folds=True))
    selected, sparse_links = sparse_sample(frames)
    runs['quarter_photos'] = compare_models(selected, geometry, sparse_links, scores, single_source)
    counts = Counter(groups.values())
    report = {
        'photos': len(frames), 'photos_per_group': dict(sorted(counts.items())),
        'quarter_photos': len(selected),
        'notes': 'IoU >= 0.5 one-to-one detections, per image. Repeated photos can show the same defect. '
                 'All runs use development data. Paired folds also exclude the full detector fold from visual-head fitting. '
                 'quarter_links thins matches; quarter_photos reruns retrieval on a fixed quarter of photos.',
        'runs': runs,
    }
    path = HERE/'validation_v9.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, indent=2) + '\n')
    temporary.replace(path)
    for name, results in runs.items():
        print(name, {label: value['ALL'] for label, value in results.items()}, flush=True)
