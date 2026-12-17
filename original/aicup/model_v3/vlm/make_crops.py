"""Build the image crops for the VLM stage (runs on the Mac, output is uploaded to the GPU server).

Each crop shows one target module with its neighbours (context), the target outlined in green.
  train : real anomalies, hard negatives (highest group-OOF CNN score), random negatives and
          synthetic defects pasted on normal modules (same generators as defect_cnn.py);
          a share of grey IR crops is re-coloured with thermal palettes like the unseen test site
  test  : top candidate modules per frame from the model_v3 cache

    python vlm/make_crops.py --out vlm_pack/crops
"""
import argparse
import json
import os
import pickle
import random
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import anomaly  # noqa: E402
import common  # noqa: E402
import decide  # noqa: E402
import defect_cnn  # noqa: E402
import seg  # noqa: E402

MAX_SIDE = 448
PAD = 0.35


def palette_luts():
    luts = [seg.ironbow_lut()]
    for cm in (cv2.COLORMAP_INFERNO, cv2.COLORMAP_MAGMA, cv2.COLORMAP_HOT):
        luts.append(cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1), cm)[:, 0, ::-1].copy())
    return luts


LUTS = palette_luts()


def colorize(rgb, rng):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    nb = g > 8
    lo, hi = np.percentile(g[nb], 1) if nb.any() else 0, np.percentile(g[nb], 99.7) if nb.any() else 255
    t = np.clip((g - lo) / max(hi - lo, 1) * rng.uniform(0.75, 1.0) + rng.uniform(0.15, 0.3), 0, 1)
    out = rng.choice(LUTS)[(t * 255).astype(np.uint8)]
    out[~nb] = 0
    return out


def context_box(poly, W, H, pad=PAD):
    p = np.asarray(poly, float)
    x0, y0 = p.min(0); x1, y1 = p.max(0)
    s = max(x1 - x0, y1 - y0)
    x0, y0, x1, y1 = x0 - pad * s, y0 - pad * s, x1 + pad * s, y1 + pad * s
    return [int(max(0, np.floor(x0))), int(max(0, np.floor(y0))), int(min(W, np.ceil(x1))), int(min(H, np.ceil(y1)))]


def paste_synth(crop, poly_local, mod, rng):
    """Paste a synthetic defect onto the target module inside a context crop (RGB uint8)."""
    w, h = defect_cnn.SIZE[mod]
    q = anomaly.quad_of(poly_local)
    top = np.linalg.norm(q[1] - q[0]); left = np.linalg.norm(q[3] - q[0])
    if top > left:
        q = np.array([q[1], q[2], q[3], q[0]], np.float32)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    Hm = cv2.getPerspectiveTransform(q, dst)
    g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    rect = cv2.warpPerspective(g, Hm, (w, h), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    synth = defect_cnn.synth_eo if mod == "EO" else defect_cnn.synth_ir
    delta = synth(rect, rng) - rect
    back = cv2.warpPerspective(delta, np.linalg.inv(Hm), (crop.shape[1], crop.shape[0]), flags=cv2.INTER_LINEAR)
    mask = np.zeros(crop.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.round(np.asarray(poly_local)).astype(np.int32)], 1)
    back *= mask
    return np.clip(crop.astype(np.float32) + back[..., None], 0, 255).astype(np.uint8)


def render(arr, poly, mod, rng=None, synth=False, recolor=False):
    H, W = arr.shape[:2]
    x0, y0, x1, y1 = context_box(poly, W, H)
    crop = np.ascontiguousarray(arr[y0:y1, x0:x1])
    local = [[x - x0, y - y0] for x, y in poly]
    if synth:
        crop = paste_synth(crop, local, mod, rng)
    if recolor:
        crop = colorize(crop, rng)
    im = Image.fromarray(crop)
    s = MAX_SIDE / max(im.size)
    im = im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))), Image.BICUBIC)
    d = ImageDraw.Draw(im)
    d.polygon([(x * s, y * s) for x, y in local], outline=(0, 255, 0), width=3)
    return im


def build_train(out_dir, meta, seed=0):
    rng = random.Random(seed)
    grp = common.groups()
    oof = {}
    for mod in ("EO", "IR"):
        z = np.load(os.path.join(common.OUT, "defect_oof_%s.npz" % mod), allow_pickle=True)
        for f, k, p in zip(z["frame"], z["k"], z["p"]):
            oof[(mod, str(f), int(k))] = float(p)
    for n, fr in enumerate(common.train_frames()):
        for mod in ("EO", "IR"):
            shapes = common.load_shapes(mod, fr)
            arr = np.asarray(common.load_image("train", mod, fr))
            pos = [k for k, s in enumerate(shapes) if s["label"] != "solar_panel"]
            neg = [k for k, s in enumerate(shapes) if s["label"] == "solar_panel"]
            hard = sorted([k for k in neg if (mod, fr, k) in oof], key=lambda k: -oof[(mod, fr, k)])[:2]
            rest = [k for k in neg if k not in hard]
            rnd = rng.sample(rest, min(2, len(rest)))
            items = [(k, 1, False, "real") for k in pos] + [(k, 0, False, "hard") for k in hard] + [(k, 0, False, "random") for k in rnd]
            if rest and rng.random() < 0.6:
                items.append((rng.choice(rest), 1, True, "synthetic"))
            for k, y, syn, kind in items:
                recolor = mod == "IR" and rng.random() < 0.4
                im = render(arr, shapes[k]["points"], mod, rng, synth=syn, recolor=recolor)
                sid = "train_%s_%s_%d_%s" % (mod, fr, k, kind)
                im.save(os.path.join(out_dir, sid + ".jpg"), quality=92)
                meta.append({"id": sid, "split": "train", "mod": mod, "frame": fr, "k": k, "group": grp[fr],
                             "label": y, "kind": kind, "recolor": recolor, "family": shapes[k].get("reason") or "",
                             "ours_p": oof.get((mod, fr, k)), "file": sid + ".jpg"})
        if n % 100 == 0:
            print("train", n, flush=True)


def build_test(out_dir, meta, k_ir_new=15, k_ir_old=6, k_eo_new=8, k_eo_old=4):
    recs = pickle.load(open(os.path.join(common.OUT, "cache_test.pkl"), "rb"))
    models = decide.fit_models(set())
    models["mode"] = {"EO": "cnn", "IR": "stack"}
    for n, r in enumerate(recs):
        new = bool(r["ir_color"])
        for mod in ("EO", "IR"):
            polys = r[mod]["polys"]
            if not polys:
                continue
            p = decide.module_probs(models, mod, r[mod]["F"], np.asarray(r[mod]["cnn"]))
            if mod == "EO":
                side = np.array([decide.short_side(q) for q in polys])
                p = np.where(side >= decide.MIN_CRACK_SIDE, p, -1.0)
                K = k_eo_new if new else k_eo_old
            else:
                K = k_ir_new if new else k_ir_old
            order = [i for i in np.argsort(-p)[:K] if p[i] >= 0.01]
            arr = np.asarray(common.load_image("test", mod, r["frame"]))
            for i in order:
                im = render(arr, polys[i], mod)
                sid = "test_%s_%s_%d" % (mod, r["frame"], i)
                im.save(os.path.join(out_dir, sid + ".jpg"), quality=92)
                meta.append({"id": sid, "split": "test", "mod": mod, "frame": r["frame"], "k": int(i), "new_site": new,
                             "ours_p": float(p[i]), "file": sid + ".jpg"})
        if n % 100 == 0:
            print("test", n, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="", choices=["", "train", "test"])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta = []
    if a.only in ("", "train"):
        build_train(a.out, meta)
    if a.only in ("", "test"):
        build_test(a.out, meta)
    name = "meta.jsonl" if not a.only else "meta_%s.jsonl" % a.only
    with open(os.path.join(os.path.dirname(a.out.rstrip("/")), name), "w", encoding="utf-8") as f:
        for m in meta:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    c = {}
    for m in meta:
        key = (m["split"], m["mod"], m.get("kind", "cand"))
        c[key] = c.get(key, 0) + 1
    print(sorted(c.items()))


if __name__ == "__main__":
    main()
