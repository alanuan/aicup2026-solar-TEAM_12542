"""Multi-frame consistency: the same physical module is seen in several consecutive frames.

1. Neighbour frames = most similar frames by global EO embedding (analysis/scene_embed.py).
2. Register neighbour masks (scale ~1 search + FFT correlation, then module-centroid refine).
3. Match modules (projected centroid inside the other polygon, mutual).
4. Aggregate anomaly logits over the matched views.

    python track.py --cache output/cache_test.pkl --split test --out output/track_test.pkl
"""
import argparse
import os
import pickle
import time

import numpy as np
from shapely.geometry import Point, Polygon

import common
import register

SCALES = np.exp(np.linspace(np.log(0.8), np.log(1.25), 15))


def frame_mask(split, mod, frame):
    return common.nonblack_mask(np.asarray(common.load_image(split, mod, frame)))


def match_modules(polys_a, polys_b, mask_a, mask_b):
    """Map modules of frame A to frame B. Returns list (len A) of index in B or -1."""
    if len(polys_a) < 3 or len(polys_b) < 3:
        return [-1] * len(polys_a)
    # register B -> A  (A_xy = s * B_xy + t)
    s, tx, ty, sc = register.coarse(mask_a, mask_b, scales=SCALES)
    if sc < 0.5:
        return [-1] * len(polys_a)
    ca = np.array([np.mean(p, 0) for p in polys_a]); cb = np.array([np.mean(p, 0) for p in polys_b])
    M = register.refine(ca, cb, s, tx, ty)  # maps B -> A
    proj_b = register.ir_to_eo(M, cb)
    pa = [Polygon(p).buffer(0) for p in polys_a]
    # B module j lands in A module i
    b_in_a = {}
    for j, c in enumerate(proj_b):
        pt = Point(c)
        for i, P in enumerate(pa):
            if P.contains(pt):
                b_in_a.setdefault(i, []).append(j)
                break
    out = [-1] * len(polys_a)
    for i, js in b_in_a.items():
        if len(js) == 1:
            out[i] = js[0]
    return out


def neighbours(frames, emb, k, sim_thr):
    E = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    S = E @ E.T
    np.fill_diagonal(S, -1)
    out = {}
    for i, f in enumerate(frames):
        idx = np.argsort(-S[i])[:k]
        out[f] = [frames[j] for j in idx if S[i, j] >= sim_thr]
    return out


def build(recs, split, emb_frames, emb, k=6, sim_thr=0.95):
    by = {r["frame"]: r for r in recs}
    frames = [f for f in emb_frames if f in by]
    e = emb[[list(emb_frames).index(f) for f in frames]]
    nb = neighbours(frames, e, k, sim_thr)
    masks = {}
    links = {}
    t0 = time.time()
    for n, f in enumerate(frames):
        for mod in ("EO", "IR"):
            if (mod, f) not in masks:
                masks[(mod, f)] = frame_mask(split, mod, f)
            for g in nb[f]:
                if (mod, g) not in masks:
                    masks[(mod, g)] = frame_mask(split, mod, g)
                m = match_modules(by[f][mod]["polys"], by[g][mod]["polys"], masks[(mod, f)], masks[(mod, g)])
                links[(mod, f, g)] = m
        if n % 50 == 0:
            print(n, len(frames), "%.0fs" % (time.time() - t0), flush=True)
        if len(masks) > 400:  # keep memory bounded
            masks.clear()
    return {"neighbours": nb, "links": links}


def smooth(P, links, nb, mod, self_weight=1.0):
    """P: {frame: prob array}. Returns {frame: aggregated prob array} (mean logit over views)."""
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    out = {}
    for f, p in P.items():
        acc = self_weight * lg(p); w = np.full(len(p), self_weight)
        for g in nb.get(f, []):
            m = links.get((mod, f, g))
            if m is None or g not in P:
                continue
            for i, j in enumerate(m):
                if j >= 0:
                    acc[i] += lg(P[g][j:j + 1])[0]; w[i] += 1
        out[f] = 1 / (1 + np.exp(-acc / w))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--sim", type=float, default=0.95)
    a = ap.parse_args()
    recs = pickle.load(open(a.cache, "rb"))
    z = np.load(os.path.join(common.OUT, "scene_embed.npz"), allow_pickle=True)
    if a.split == "test":
        frames, emb = list(z["te"]), z["Ete"]
    else:
        frames, emb = list(z["tr"]), z["Etr"]
    res = build(recs, a.split, frames, emb, a.k, a.sim)
    pickle.dump(res, open(a.out, "wb"))
    n = sum(len(v) for v in res["neighbours"].values())
    print("saved", a.out, "neighbour pairs", n)


if __name__ == "__main__":
    main()
