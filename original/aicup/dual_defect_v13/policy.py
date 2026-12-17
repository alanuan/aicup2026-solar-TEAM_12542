from collections import defaultdict
import cv2
import numpy as np
from scipy.spatial import cKDTree


def thermal_links(rows, registrations):
    by_frame = defaultdict(list)
    for r in rows:
        hull = cv2.convexHull(np.float32(r['poly'])).reshape(-1, 2)
        if len(hull) >= 3 and cv2.contourArea(hull) > 1:
            by_frame[r['frame']].append((r['k'], hull, hull.mean(0)))
    trees = {f: cKDTree([v[2] for v in items]) for f, items in by_frame.items()}
    result = []
    for a, b, mat, support, target_support in registrations:
        if a not in trees or b not in trees:
            continue
        mat = np.asarray(mat)
        used = []
        for k, q, center in by_frame[a]:
            area = cv2.contourArea(q)
            radius = max(14., .9 * np.sqrt(area))
            if np.count_nonzero(np.linalg.norm(support-center, axis=1) < radius) < 2:
                continue
            projected = cv2.transform(q[None], mat)[0]
            center_b = projected.mean(0)
            j = int(trees[b].query(center_b)[1])
            key, other, center2 = by_frame[b][j]
            area_b = cv2.contourArea(other)
            if np.linalg.norm(center_b-center2) > .2*np.sqrt(area_b):
                continue
            if np.count_nonzero(np.linalg.norm(target_support-center2, axis=1) < max(14.,.9*np.sqrt(area_b))) < 2:
                continue
            inter = cv2.intersectConvexConvex(projected, other)[0]
            overlap = inter / max(1., cv2.contourArea(projected)+area_b-inter)
            if overlap >= .80:
                used.append((overlap,k,key))
        assigned = set()
        for overlap,k,key in sorted(used,reverse=True):
            if key not in assigned:
                result.append([a,k,b,key,overlap])
                assigned.add(key)
    return result


def revise(rows, scores, links):
    indices = {(r['frame'], r['k']): i for i, r in enumerate(rows)}
    peers = defaultdict(dict)
    for a, k, b, j, quality in links:
        i = indices.get((a,k))
        h = indices.get((b,j))
        if i is None or h is None or quality < .80 or a == b:
            continue
        peers[i][b] = scores[h]
        peers[h][a] = scores[i]
    updated = scores.copy()
    for i, matches in peers.items():
        if len(matches) >= 2:
            middle = np.median(list(matches.values()))
            updated[i] += .6 * np.clip(middle-scores[i], -4., 4.)
    return updated
