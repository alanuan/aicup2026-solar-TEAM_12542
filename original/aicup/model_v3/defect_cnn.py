"""Reference-based defect classifier trained with synthetic defects.

Input = 3 grey channels: [module, frame template, module - template]. The template is the
pixel-wise median of all (flip-aligned) modules of the same frame, so the network judges each
module relative to its own scene. Training positives are real anomalies plus synthetic ones
(white chips, crack lines, shattered glass, dark stains for EO; hot blobs, hot cells, hot bands
for IR) pasted on normal modules; negatives get glare, shadow and gradient augmentation.

    python defect_cnn.py build                    # cache rectified training modules
    python defect_cnn.py logo --mod EO            # leave-one-group-out check on real anomalies
    python defect_cnn.py train --mod EO           # final model on all groups
"""
import argparse
import math
import os
import pickle
import random
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

import anomaly
import common

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
SIZE = {"EO": (128, 208), "IR": (80, 128)}  # (w, h)
NEG_PER_FRAME = 30
CACHE = os.path.join(common.OUT, "defect_cache_{}.pkl")


# --------------------------------------------------------------------------- rectification

def rect_gray(gray, poly, mod):
    w, h = SIZE[mod]
    q = anomaly.quad_of(poly)
    top = np.linalg.norm(q[1] - q[0]); left = np.linalg.norm(q[3] - q[0])
    if top > left:
        q = np.array([q[1], q[2], q[3], q[0]], np.float32)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    H = cv2.getPerspectiveTransform(q, dst)
    return cv2.warpPerspective(gray, H, (w, h), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


def frame_modules(arr, polys, mod):
    """Returns (crops N x h x w uint8 flip-aligned to template, template h x w uint8)."""
    g = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    C = np.stack([rect_gray(g, p, mod) for p in polys]).astype(np.float32)
    w, h = SIZE[mod]
    core = (slice(6, h - 6), slice(6, w - 6))
    if len(C) >= 3:
        T = np.median(C, 0)
        for _ in range(2):
            al = []
            for c in C:
                opts = [c, c[:, ::-1], c[::-1, :], c[::-1, ::-1]]
                errs = [np.abs((o - np.median(o)) - (T - np.median(T)))[core].mean() for o in opts]
                al.append(opts[int(np.argmin(errs))])
            C = np.stack(al)
            T = np.median(C, 0)
    else:
        T = np.stack([cv2.medianBlur(c.astype(np.uint8), 21).astype(np.float32) for c in C]).mean(0)
    return np.clip(C, 0, 255).astype(np.uint8), np.clip(T, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- cache of training modules

def build_cache(mod, seed=0):
    rng = random.Random(seed)
    grp = common.groups()
    items = {"crop": [], "tmpl": [], "y": [], "group": [], "frame": [], "fid": [], "k": []}
    tmpls = []
    for i, fr in enumerate(common.train_frames()):
        shapes = common.load_shapes(mod, fr)
        arr = np.asarray(common.load_image("train", mod, fr))
        C, T = frame_modules(arr, [s["points"] for s in shapes], mod)
        tid = len(tmpls); tmpls.append(T)
        idx = list(range(len(shapes)))
        pos = [k for k in idx if shapes[k]["label"] != "solar_panel"]
        neg = [k for k in idx if shapes[k]["label"] == "solar_panel"]
        rng.shuffle(neg)
        for k in pos + neg[:NEG_PER_FRAME]:
            items["crop"].append(C[k]); items["tmpl"].append(tid); items["y"].append(int(k in pos))
            items["group"].append(grp[fr]); items["frame"].append(fr); items["fid"].append(i); items["k"].append(k)
        if i % 200 == 0:
            print(mod, "cache", i, flush=True)
    out = {k: np.array(v) for k, v in items.items()}
    out["crop"] = np.stack(items["crop"]); out["templates"] = np.stack(tmpls)
    with open(CACHE.format(mod), "wb") as f:
        pickle.dump(out, f)
    print("cached", mod, out["crop"].shape, "positives", out["y"].sum())


# --------------------------------------------------------------------------- synthetic defects

def _blob_poly(rng, cx, cy, r, n=None):
    n = n or rng.randint(6, 11)
    ang = np.sort(np.array([rng.uniform(0, 2 * math.pi) for _ in range(n)]))
    rad = np.array([r * rng.uniform(0.45, 1.2) for _ in range(n)])
    return np.stack([cx + rad * np.cos(ang), cy + rad * np.sin(ang)], 1).astype(np.int32)


def _walk(rng, h, w, length, x=None, y=None, a=None):
    x = rng.uniform(0, w) if x is None else x
    y = rng.uniform(0, h) if y is None else y
    a = rng.uniform(0, 2 * math.pi) if a is None else a
    pts = [(x, y)]
    for _ in range(int(length / 4)):
        a += rng.gauss(0, 0.35)
        x += 4 * math.cos(a); y += 4 * math.sin(a)
        pts.append((x, y))
    return np.array(pts, np.int32)


def synth_eo(img, rng):
    """img: h x w float32 grey. Adds one random crack-like defect. Returns new image."""
    h, w = img.shape
    hi = np.percentile(img, 97)
    lo = np.percentile(img, 5)
    out = img.copy()
    kind = rng.choice(["chips", "chips", "line", "line", "shatter", "stain"])
    layer = np.zeros_like(img)
    if kind == "chips":
        for _ in range(rng.randint(1, 4)):
            cx, cy, r = rng.uniform(5, w - 5), rng.uniform(5, h - 5), rng.uniform(2.5, 0.09 * w + 3)
            cv2.fillPoly(layer, [_blob_poly(rng, cx, cy, r)], 1.0)
            if rng.random() < 0.5:
                for _ in range(rng.randint(1, 3)):
                    cv2.polylines(layer, [_walk(rng, h, w, rng.uniform(8, 40), cx, cy)], False, 1.0, 1)
        val = rng.uniform(max(hi, 180), 255)
        layer = cv2.GaussianBlur(layer, (0, 0), rng.uniform(0.4, 1.0))
        out = out * (1 - layer) + val * layer
    elif kind == "line":
        for _ in range(rng.randint(1, 3)):
            p = _walk(rng, h, w, rng.uniform(25, 160))
            cv2.polylines(layer, [p], False, 1.0, rng.choice([1, 1, 2, 3]))
            for _ in range(rng.randint(0, 2)):
                j = rng.randrange(len(p))
                cv2.polylines(layer, [_walk(rng, h, w, rng.uniform(10, 50), *p[j])], False, 1.0, 1)
        layer = cv2.GaussianBlur(layer, (0, 0), rng.uniform(0.3, 0.8))
        delta = rng.uniform(50, 130) * (1 if rng.random() < 0.7 else -1)
        out = out + delta * layer
    elif kind == "shatter":
        cx, cy = rng.uniform(10, w - 10), rng.uniform(10, h - 10)
        for _ in range(rng.randint(5, 14)):
            cv2.polylines(layer, [_walk(rng, h, w, rng.uniform(15, 70), cx, cy)], False, 1.0, 1)
        cv2.fillPoly(layer, [_blob_poly(rng, cx, cy, rng.uniform(2, 6))], 1.0)
        layer = cv2.GaussianBlur(layer, (0, 0), 0.5)
        out = out + rng.uniform(50, 120) * layer
    else:  # stain
        cx, cy, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(8, 0.35 * w)
        cv2.fillPoly(layer, [_blob_poly(rng, cx, cy, r)], 1.0)
        layer = cv2.GaussianBlur(layer, (0, 0), rng.uniform(1.5, 5))
        target = rng.uniform(max(lo - 40, 0), lo + 10)
        out = out * (1 - 0.85 * layer) + target * 0.85 * layer
    return np.clip(out, 0, 255)


def synth_ir(img, rng):
    h, w = img.shape
    med = np.median(img); hi = np.percentile(img, 99)
    out = img.copy()
    kind = rng.choice(["blob", "blob", "cell", "band", "cells"])
    amp = rng.uniform(max(15, (hi - med) * 0.8), 90)
    layer = np.zeros_like(img)
    if kind == "blob":
        cx, cy, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(2, 0.12 * w + 2)
        yy, xx = np.mgrid[0:h, 0:w]
        layer = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r)).astype(np.float32)
    elif kind in ("cell", "cells"):
        ncol, nrow = 6, 10
        cw, ch = w / ncol, h / nrow
        for _ in range(1 if kind == "cell" else rng.randint(2, 6)):
            c, r = rng.randrange(ncol), rng.randrange(nrow)
            cv2.rectangle(layer, (int(c * cw), int(r * ch)), (int((c + 1) * cw), int((r + 1) * ch)), 1.0, -1)
        layer = cv2.GaussianBlur(layer, (0, 0), 1.0)
        amp *= 0.7
    else:
        third = rng.randrange(3)
        if rng.random() < 0.5:
            cv2.rectangle(layer, (int(third * w / 3), 0), (int((third + 1) * w / 3), h), 1.0, -1)
        else:
            cv2.rectangle(layer, (0, int(third * h / 3)), (w, int((third + 1) * h / 3)), 1.0, -1)
        layer = cv2.GaussianBlur(layer, (0, 0), 1.5)
        amp *= 0.6
    out = out + amp * layer
    return np.clip(out, 0, 255)


def nuisance(img, rng, mod):
    """Photometric nuisances that must NOT be called defects."""
    h, w = img.shape
    out = img.astype(np.float32)
    if rng.random() < 0.35:  # smooth glare / hot sky reflection
        cx, cy, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(0.2 * w, 1.0 * w)
        yy, xx = np.mgrid[0:h, 0:w]
        out = out + rng.uniform(20, 90) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r))
    if rng.random() < 0.35:  # gradient / partial shadow
        gx, gy = rng.uniform(-1, 1), rng.uniform(-1, 1)
        yy, xx = np.mgrid[0:h, 0:w]
        out = out + rng.uniform(-40, 40) * ((xx / w - 0.5) * gx + (yy / h - 0.5) * gy)
    c = rng.uniform(0.7, 1.3); b = rng.uniform(-25, 25)
    out = (out - out.mean()) * c + out.mean() + b
    if rng.random() < 0.3:
        out = out + np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(2, 7), out.shape)
    if rng.random() < 0.2:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.5, 1.0))
    return np.clip(out, 0, 255)


# --------------------------------------------------------------------------- model

class Net(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.r = torchvision.models.resnet18(weights=w)
        self.r.fc = nn.Linear(512, 1)

    def forward(self, x):
        return self.r(x).squeeze(1)


def make_input(crop, tmpl):
    """crop, tmpl: B x h x w float [0,255] -> B x 3 x h x w normalised."""
    c = crop / 255.0; t = tmpl / 255.0
    c = c - c.mean((1, 2), keepdims=True); t = t - t.mean((1, 2), keepdims=True)
    return np.stack([c * 4, t * 4, (c - t) * 4], 1).astype(np.float32)


class Batcher:
    def __init__(self, data, sel, mod, seed=0, real_pos=True):
        self.d = data; self.mod = mod
        self.rng = random.Random(seed)
        y = data["y"][sel]
        idx = np.nonzero(sel)[0]
        self.neg = idx[y == 0].tolist(); self.pos = idx[y == 1].tolist() if real_pos else []
        g = data["group"]
        self.neg_by_group = {}
        for k in self.neg:
            self.neg_by_group.setdefault(g[k], []).append(k)
        self.groups = sorted(self.neg_by_group)

    def pick_neg(self):
        grp = self.rng.choice(self.groups)
        return self.rng.choice(self.neg_by_group[grp])

    def batch(self, n):
        crops, tmpls, ys = [], [], []
        synth = synth_eo if self.mod == "EO" else synth_ir
        for _ in range(n):
            u = self.rng.random()
            if u < 0.4:
                k = self.pick_neg(); y = 0
                img = self.d["crop"][k].astype(np.float32)
            elif u < 0.85 or not self.pos:
                k = self.pick_neg(); y = 1
                img = synth(self.d["crop"][k].astype(np.float32), self.rng)
            else:
                k = self.rng.choice(self.pos); y = 1
                img = self.d["crop"][k].astype(np.float32)
            T = self.d["templates"][self.d["tmpl"][k]].astype(np.float32)
            img = nuisance(img, self.rng, self.mod)
            f = self.rng.randrange(4)
            if f & 1:
                img, T = img[:, ::-1], T[:, ::-1]
            if f & 2:
                img, T = img[::-1], T[::-1]
            crops.append(img); tmpls.append(T); ys.append(y)
        x = make_input(np.stack(crops), np.stack(tmpls))
        return torch.from_numpy(x), torch.tensor(ys, dtype=torch.float32)


def train_model(data, sel, mod, iters, seed=0, real_pos=True, log=True):
    torch.manual_seed(seed)
    b = Batcher(data, sel, mod, seed, real_pos)
    net = Net().to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=iters, pct_start=0.05)
    net.train(); t0 = time.time()
    for it in range(iters):
        x, y = b.batch(48)
        with torch.autocast(DEVICE.type, dtype=torch.bfloat16, enabled=DEVICE.type == "mps"):
            logit = net(x.to(DEVICE))
        loss = F.binary_cross_entropy_with_logits(logit.float(), y.to(DEVICE))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if log and (it % 200 == 0 or it == iters - 1):
            print("  iter %d loss %.4f %.0fs" % (it, loss.item(), time.time() - t0), flush=True)
    return net.eval()


@torch.no_grad()
def score(net, crops, tmpls):
    out = []
    for s in range(0, len(crops), 256):
        x = torch.from_numpy(make_input(crops[s:s + 256].astype(np.float32), tmpls[s:s + 256].astype(np.float32)))
        out.append(torch.sigmoid(net(x.to(DEVICE)).float()).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def load_cache(mod):
    with open(CACHE.format(mod), "rb") as f:
        return pickle.load(f)


def logo(mod, iters):
    from sklearn.metrics import roc_auc_score, average_precision_score
    d = load_cache(mod)
    pos_groups = sorted(set(d["group"][d["y"] == 1]))
    for g in pos_groups:
        te = d["group"] == g
        net = train_model(d, ~te, mod, iters, log=False)
        p = score(net, d["crop"][te], d["templates"][d["tmpl"][te]])
        y = d["y"][te]
        # within-frame top-1 hit rate
        fr = d["frame"][te]
        hit = tot = 0
        for f in np.unique(fr[y == 1]):
            m = fr == f
            tot += y[m].sum(); hit += y[m][np.argsort(-p[m])[:y[m].sum()]].sum()
        print("%s holdout %s: AUC %.3f AP %.3f  top-k hit %d/%d   p(pos) median %.2f  p(neg) q90 %.2f q99 %.2f" % (
            mod, g, roc_auc_score(y, p), average_precision_score(y, p), hit, tot, np.median(p[y == 1]),
            np.quantile(p[y == 0], 0.9), np.quantile(p[y == 0], 0.99)), flush=True)


FOLDS = [("G01", "G05", "G09"), ("G02", "G06", "G10"), ("G03", "G07", "G11"), ("G04", "G08", "G12")]


def oof(mod, iters):
    """Group-fold out-of-fold scores for every cached module (for stacking with the feature model)."""
    d = load_cache(mod)
    p = np.zeros(len(d["y"]))
    for fold in FOLDS:
        te = np.isin(d["group"], fold)
        net = train_model(d, ~te, mod, iters, log=False)
        p[te] = score(net, d["crop"][te], d["templates"][d["tmpl"][te]])
        print(mod, "fold", fold, "done", flush=True)
    np.savez(os.path.join(common.OUT, "defect_oof_%s.npz" % mod), p=p, frame=d["frame"], k=d["k"], y=d["y"], group=d["group"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "logo", "train", "oof"])
    ap.add_argument("--mod", default="EO")
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--exclude", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.cmd == "build":
        build_cache(a.mod)
    elif a.cmd == "logo":
        logo(a.mod, a.iters)
    elif a.cmd == "oof":
        oof(a.mod, a.iters)
    else:
        d = load_cache(a.mod)
        sel = ~np.isin(d["group"], [x for x in a.exclude.split(",") if x])
        net = train_model(d, sel, a.mod, a.iters)
        out = a.out or os.path.join(common.OUT, "defect_%s.pt" % a.mod)
        torch.save(net.state_dict(), out)
        print("saved", out)


if __name__ == "__main__":
    main()
