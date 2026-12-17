"""Local re-implementation of the official AI CUP scoring (author-kit_1012/README.md sections 5-7).

F1_TIoU is reproduced exactly. F1_TEXT needs the hidden root-cause categories and reference
sentences, so here it is only computed when the caller supplies a category id and reference
sentences per GT (see `text_score`).
"""
from collections import defaultdict

from shapely.geometry import Polygon, box
from shapely.ops import unary_union

CLASSES = ("solar_panel", "hotspot", "crack")
ANOMALY = ("hotspot", "crack")


def to_polygon(points):
    """Official rule: 2 points -> axis-aligned box; >=3 -> polygon; invalid -> buffer(0); area 0 -> None."""
    try:
        if len(points) == 2:
            (x1, y1), (x2, y2) = points
            g = box(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        else:
            g = Polygon([tuple(p) for p in points])
            if not g.is_valid:
                g = g.buffer(0)
    except Exception:
        return None
    if g.is_empty or g.area <= 0:
        return None
    return g


def _iou(a, b, inter):
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def image_class_sums(gts, preds):
    """gts, preds: lists of shapely polygons (pred may be None = invalid). Returns (sum_r, sum_s)."""
    n_g = len(gts)
    inter = [[0.0] * n_g for _ in preds]
    for j, p in enumerate(preds):
        if p is None:
            continue
        pb = p.bounds
        for i, g in enumerate(gts):
            gb = g.bounds
            if pb[0] >= gb[2] or gb[0] >= pb[2] or pb[1] >= gb[3] or gb[1] >= pb[3]:
                continue
            a = p.intersection(g).area
            if a > 0:
                inter[j][i] = a
    # recall
    sum_r = 0.0
    for i, g in enumerate(gts):
        best_j, best_a = -1, 0.0
        for j in range(len(preds)):
            if inter[j][i] > best_a:
                best_a, best_j = inter[j][i], j
        if best_j >= 0:
            sum_r += _iou(g, preds[best_j], best_a) * (best_a / g.area)
    # precision with duplicate suppression
    best_for_gt = {}
    for j, p in enumerate(preds):
        if p is None:
            continue
        best_i, best_a = -1, 0.0
        for i in range(n_g):
            if inter[j][i] > best_a:
                best_a, best_i = inter[j][i], i
        if best_i < 0:
            continue
        g = gts[best_i]
        s = _iou(p, g, best_a)
        others = [gts[i] for i in range(n_g) if i != best_i and inter[j][i] > 0]
        if others:
            o_area = p.intersection(unary_union(others).difference(g)).area
            s *= 1.0 - o_area / p.area
        if best_i not in best_for_gt or s > best_for_gt[best_i]:
            best_for_gt[best_i] = s
    return sum_r, sum(best_for_gt.values())


def match_pairs(gts, preds):
    """Greedy one-to-one matching with IoU >= 0.5. Returns list of (gt_index, pred_index, iou)."""
    cands = []
    for i, g in enumerate(gts):
        for j, p in enumerate(preds):
            if p is None or not g.intersects(p):
                continue
            a = g.intersection(p).area
            iou = _iou(g, p, a)
            if iou >= 0.5:
                cands.append((-iou, i, j))
    cands.sort()
    used_g, used_p, out = set(), set(), []
    for niou, i, j in cands:
        if i in used_g or j in used_p:
            continue
        used_g.add(i); used_p.add(j)
        out.append((i, j, -niou))
    return out


def score(gt_by_image, pred_by_image):
    """gt_by_image / pred_by_image: {image_key: [ {label, points, ...}, ... ]}.

    Returns dict with per-class F1, F1_TIoU, raw sums and the list of anomaly matches
    (image, gt_obj, pred_obj) for text scoring.
    """
    sums = {c: [0, 0, 0.0, 0.0] for c in CLASSES}  # n_gt, n_pred, sum_r, sum_s
    matches = []
    for key, gobjs in gt_by_image.items():
        pobjs = pred_by_image.get(key, [])
        for c in CLASSES:
            gl = [o for o in gobjs if o["label"] == c]
            pl = [o for o in pobjs if o["label"] == c]
            gp = [to_polygon(o["points"]) for o in gl]
            keep = [k for k, g in enumerate(gp) if g is not None]
            gl = [gl[k] for k in keep]; gp = [gp[k] for k in keep]
            pp = [to_polygon(o["points"]) for o in pl]
            sums[c][0] += len(gp); sums[c][1] += len(pp)
            if gp and pp:
                r, s = image_class_sums(gp, pp)
                sums[c][2] += r; sums[c][3] += s
            if c in ANOMALY and gp and pp:
                for i, j, iou in match_pairs(gp, pp):
                    matches.append((key, gl[i], pl[j], iou))
    f1 = {}
    for c, (ng, npd, r, s) in sums.items():
        if ng == 0 and npd == 0:
            continue
        R = r / ng if ng else 0.0
        P = s / npd if npd else 0.0
        f1[c] = 2 * R * P / (R + P) if R + P > 0 else 0.0
    tiou = sum(f1.values()) / len(f1) if f1 else 0.0
    return {"F1_TIoU": tiou, "classes": f1, "sums": sums, "matches": matches}


def f1_text_from_category_means(means):
    """means: {category: mean s or None if no matched GT}. Official aggregation (section 7.5)."""
    if not means:
        return 0.0, 0.0
    if any(m is None or m <= 0 for m in means.values()):
        return 0.0, 0.0
    raw = len(means) / sum(1.0 / m for m in means.values())
    return min(max((raw - 0.30) / 0.40, 0.0), 1.0), raw
