"""Stage 1 (expensive): segmentation + per-module features + EO/IR correspondence, cached to disk.

    python extract.py --seg output/seg_full.pt --split test --out output/cache_test.pkl
    python extract.py --seg output/seg_foldA.pt --split train --groups G02,G05,G06,G07,G11,G12 --out output/cache_foldA.pkl
"""
import argparse
import os
import pickle
import time

import numpy as np
from shapely.geometry import Point, Polygon

import anomaly
import common
import register
import seg


def correspond(eo_polys, ir_polys, eo_mask, ir_mask):
    if not eo_polys or not ir_polys:
        return [-1] * len(ir_polys), None
    s, tx, ty, sc = register.coarse(eo_mask, ir_mask)
    ec = np.array([np.mean(p, 0) for p in eo_polys]); ic = np.array([np.mean(p, 0) for p in ir_polys])
    M = register.refine(ec, ic, s, tx, ty)
    proj = register.ir_to_eo(M, ic)
    eps = [Polygon(p).buffer(0) for p in eo_polys]
    out = []
    for c in proj:
        pt = Point(c)
        hit = [k for k, P in enumerate(eps) if P.contains(pt)]
        out.append(hit[0] if hit else -1)
    return out, M


def extract(models, split, fr):
    rec = {"frame": fr}
    masks = {}
    for mod in ("EO", "IR"):
        img = common.load_image(split, mod, fr)
        arr = np.asarray(img)
        polys = seg.segment(models, img, mod)
        F_, names = (anomaly.frame_features(arr, polys, mod)[:2]) if polys else (np.zeros((0, 0)), [])
        rec[mod] = {"polys": polys, "F": F_}
        masks[mod] = common.nonblack_mask(arr)
        rec["names"] = names or rec.get("names", [])
        if mod == "IR":
            rec["ir_color"] = common.is_color_ir(img)
    corr, M = correspond(rec["EO"]["polys"], rec["IR"]["polys"], masks["EO"], masks["IR"])
    rec["corr"] = corr
    rec["M"] = M
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", default=os.path.join(common.OUT, "seg_full.pt"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--groups", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    models = [seg.load_model(w) for w in a.seg.split(",")]
    if a.split == "test":
        frames = common.test_frames()
    else:
        grp = common.groups()
        sel = set(a.groups.split(",")) if a.groups else None
        frames = [f for f in common.train_frames() if sel is None or grp[f] in sel]
    if a.limit:
        frames = frames[:a.limit]
    recs = []
    t0 = time.time()
    for i, fr in enumerate(frames):
        recs.append(extract(models, a.split, fr))
        if i % 50 == 0:
            print(i, len(frames), "%.0fs" % (time.time() - t0), flush=True)
    with open(a.out, "wb") as f:
        pickle.dump(recs, f)
    print("saved", a.out, len(recs))


if __name__ == "__main__":
    main()
