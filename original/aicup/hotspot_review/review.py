"""Combine independent IR detections in the coordinate system of each image."""
import numpy as np
from scipy.special import logit
from shapely.strtree import STRtree
import metric

HOT_THRESHOLD = .69
MULTIVIEW_THRESHOLD = .99
VLM_THRESHOLD = .6224745512008667  # cutoff of the 151 old-site IR predictions in V9
FRAME_CAP = 3


def relative_odds(prob, threshold):
    return logit(np.clip(prob, 1e-5, 1-1e-5)) - logit(threshold)


def align(polygons, expert):
    scores = np.full(len(polygons), np.nan)
    shapes = [metric.to_polygon(entry[0]) for entry in expert]
    valid = [i for i, p in enumerate(shapes) if p is not None]
    if not valid:
        return scores
    index = STRtree([shapes[i] for i in valid])
    edges = []
    for i, polygon in enumerate(polygons):
        shape = metric.to_polygon(polygon)
        if shape is None:
            continue
        for j in index.query(shape):
            k = valid[j]
            other = shapes[k]
            area = shape.intersection(other).area
            iou = area / max(1e-9, shape.area + other.area - area)
            if iou >= .5:
                edges.append((iou, i, k))
    used = set()
    for _, i, k in sorted(edges, reverse=True):
        if np.isnan(scores[i]) and k not in used:
            scores[i] = expert[k][1] if expert[k][2] <= .91 else 0.
            used.add(k)
    return scores


def select(scores, threshold):
    use = scores >= threshold
    if use.sum() > FRAME_CAP:
        keep = np.argsort(-np.where(use, scores, -np.inf))[:FRAME_CAP]
        use[:] = False
        use[keep] = True
    return use


def revise(thermal, expert, original, original_score, threshold=VLM_THRESHOLD):
    # Bound the second opinion, especially where two segmentations disagree near an edge.
    known = np.isfinite(expert)
    margin = relative_odds(thermal, MULTIVIEW_THRESHOLD) + 2*np.clip(relative_odds(expert, HOT_THRESHOLD), -3, 3)
    result = original.copy()
    result[known & (expert >= HOT_THRESHOLD) & (margin >= 0)] = True
    result[known & (expert < HOT_THRESHOLD) & (margin < 0)] = False
    if result.sum() > FRAME_CAP:
        strength = np.where(known, margin, relative_odds(original_score, threshold))
        keep = np.argsort(-np.where(result, strength, -np.inf))[:FRAME_CAP]
        result[:] = False
        result[keep] = True
    return result


def measure(frames, truth, decisions):
    pred = {f: [dict(label='hotspot', points=polygons[i]) for i in np.flatnonzero(decisions[f])]
            for f, polygons in frames.items()}
    actual = {f: truth[f] for f in frames}
    sc = metric.score(actual, pred)
    n, count, *_ = sc['sums']['hotspot']
    tp = len(sc['matches'])
    return dict(photos=len(frames), gt=n, tp=tp, fp=count-tp, fn=n-tp,
                precision=tp/count if count else 0., recall=tp/n if n else 0.,
                tiou=sc['classes'].get('hotspot', 0.))
