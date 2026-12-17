"""Module instance segmentation for model_v3.

The de-identified frames are black everywhere except inside the annotated modules, so the
outer outline of the module union is given by the image itself. The network only has to find
where adjacent modules meet. It predicts per pixel: 0 background, 1 module interior,
2 module boundary. Interiors are split into instances, every non-black pixel is assigned to
its nearest interior, and each region is turned into a polygon.

Usage:
    python seg.py train --holdout G02,G05 --out output/seg_foldA.pt
    python seg.py train --out output/seg_full.pt
    python seg.py evaluate --weights output/seg_foldA.pt --groups G02,G05
"""
import argparse
import math
import os
import random
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from scipy import ndimage

import common

CROP = 384
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# --------------------------------------------------------------------------- data

def render_target(shapes, mask, scale, thickness=3):
    h, w = mask.shape
    t = np.zeros((h, w), np.uint8)
    polys = [np.round(np.array(s["points"], np.float64) * scale).astype(np.int32) for s in shapes]
    for p in polys:
        cv2.fillPoly(t, [p], 1)
    for p in polys:
        cv2.polylines(t, [p], True, 2, thickness)
    t[~mask] = 0
    return t


def load_work(split, mod, frame):
    img = common.load_image(split, mod, frame)
    s = common.WORK_SCALE[mod]
    w, h = img.size
    arr = cv2.resize(np.asarray(img), (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return arr


def build_cache(frames):
    items = []
    grp = common.groups()
    for i, fr in enumerate(frames):
        for mod in ("EO", "IR"):
            arr = load_work("train", mod, fr)
            mask = common.nonblack_mask(arr)
            tgt = render_target(common.load_shapes(mod, fr), mask, common.WORK_SCALE[mod])
            items.append({"img": arr, "tgt": tgt, "mod": mod, "group": grp[fr], "frame": fr})
        if i % 200 == 0:
            print("  cached", i, "/", len(frames), flush=True)
    return items


def ironbow_lut():
    pts = [(0.0, (0, 0, 0)), (0.12, (25, 0, 80)), (0.3, (110, 0, 150)), (0.5, (200, 30, 110)),
           (0.65, (240, 90, 30)), (0.8, (252, 170, 0)), (0.92, (255, 230, 60)), (1.0, (255, 255, 235))]
    xs = np.linspace(0, 1, 256)
    lut = np.stack([np.interp(xs, [p[0] for p in pts], [p[1][c] for p in pts]) for c in range(3)], 1)
    return lut.astype(np.uint8)


def palette_luts():
    luts = [ironbow_lut()]
    for cm in (cv2.COLORMAP_INFERNO, cv2.COLORMAP_MAGMA, cv2.COLORMAP_HOT, cv2.COLORMAP_PLASMA):
        lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1), cm)[:, 0, ::-1]
        luts.append(lut.copy())
    return torch.tensor(np.stack(luts), dtype=torch.float32) / 255.0  # P x 256 x 3


class Sampler:
    def __init__(self, items, seed=0):
        self.items = items
        self.rng = random.Random(seed)
        by_group = {}
        for k, it in enumerate(items):
            by_group.setdefault((it["mod"], it["group"]), []).append(k)
        self.keys = sorted(by_group)
        self.by_group = by_group
        # sqrt-balanced group sampling so G01/G04 do not dominate
        wts = np.array([math.sqrt(len(by_group[k])) for k in self.keys])
        self.wts = wts / wts.sum()

    def sample(self):
        key = self.keys[np.searchsorted(np.cumsum(self.wts), self.rng.random())]
        it = self.items[self.rng.choice(self.by_group[key])]
        img, tgt = it["img"], it["tgt"]
        h, w = tgt.shape
        s = math.exp(self.rng.uniform(math.log(0.55), math.log(1.7)))
        src = max(16, int(round(CROP / s)))
        ys, xs = np.nonzero(tgt[::8, ::8])
        if len(ys) and self.rng.random() < 0.9:
            j = self.rng.randrange(len(ys))
            cy, cx = ys[j] * 8, xs[j] * 8
        else:
            cy, cx = self.rng.randrange(h), self.rng.randrange(w)
        y0 = cy - src // 2 + self.rng.randrange(-src // 4, src // 4 + 1)
        x0 = cx - src // 2 + self.rng.randrange(-src // 4, src // 4 + 1)
        ci = np.zeros((src, src, 3), np.uint8)
        ct = np.zeros((src, src), np.uint8)
        ya, yb = max(0, y0), min(h, y0 + src)
        xa, xb = max(0, x0), min(w, x0 + src)
        if yb > ya and xb > xa:
            ci[ya - y0:yb - y0, xa - x0:xb - x0] = img[ya:yb, xa:xb]
            ct[ya - y0:yb - y0, xa - x0:xb - x0] = tgt[ya:yb, xa:xb]
        ci = cv2.resize(ci, (CROP, CROP), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        ct = cv2.resize(ct, (CROP, CROP), interpolation=cv2.INTER_NEAREST)
        k = self.rng.randrange(4)
        ci, ct = np.rot90(ci, k), np.rot90(ct, k)
        if self.rng.random() < 0.5:
            ci, ct = ci[:, ::-1], ct[:, ::-1]
        return np.ascontiguousarray(ci), np.ascontiguousarray(ct), it["mod"]

    def batch(self, n):
        out = [self.sample() for _ in range(n)]
        x = torch.from_numpy(np.stack([o[0] for o in out])).permute(0, 3, 1, 2).float() / 255.0
        y = torch.from_numpy(np.stack([o[1] for o in out])).long()
        return x, y, [o[2] for o in out]


def color_augment(x, mods, luts, rng):
    """x: Bx3xHxW in [0,1] on device. Photometric augmentation incl. pseudo-colour IR."""
    out = []
    for i in range(x.shape[0]):
        xi = x[i]
        black = xi.max(0, keepdim=True)[0] < (8 / 255)
        if mods[i] == "IR":
            g = xi.mean(0)
            # random contrast stretch then (often) a thermal palette
            lo, hi = rng.uniform(0.0, 0.35), rng.uniform(0.65, 1.0)
            g = ((g - lo) / (hi - lo)).clamp(0, 1)
            if rng.random() < 0.5:
                g = 1 - g if rng.random() < 0.1 else g
                lut = luts[rng.randrange(luts.shape[0])].to(xi.device)
                xi = lut[(g * 255).long()].permute(2, 0, 1)
            else:
                xi = g.unsqueeze(0).repeat(3, 1, 1)
        else:
            if rng.random() < 0.8:  # hue/tint: random channel mixing close to identity
                m = torch.eye(3) + torch.empty(3, 3).uniform_(-0.25, 0.25)
                m = m / m.sum(1, keepdim=True)
                xi = torch.einsum("ij,jhw->ihw", m.to(xi.device), xi)
            if rng.random() < 0.15:
                xi = xi.mean(0, keepdim=True).repeat(3, 1, 1)
            if rng.random() < 0.3:  # sun glare blob
                h, w = xi.shape[1:]
                yy, xx = torch.meshgrid(torch.arange(h, device=xi.device), torch.arange(w, device=xi.device), indexing="ij")
                cy, cx, r = rng.uniform(0, h), rng.uniform(0, w), rng.uniform(20, 160)
                blob = torch.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r))
                xi = xi + rng.uniform(0.2, 0.8) * blob
        c = rng.uniform(0.6, 1.4); b = rng.uniform(-0.2, 0.2); gm = math.exp(rng.uniform(-0.4, 0.4))
        xi = ((xi.clamp(0, 1) ** gm) - 0.5) * c + 0.5 + b
        if rng.random() < 0.3:
            xi = xi + torch.randn_like(xi) * rng.uniform(0.01, 0.05)
        if rng.random() < 0.2:
            xi = F.avg_pool2d(xi.unsqueeze(0), 3, 1, 1)[0]
        xi = xi.clamp(0, 1)
        xi = torch.where(black.expand_as(xi), torch.zeros_like(xi), xi)
        out.append(xi)
    return torch.stack(out)


# --------------------------------------------------------------------------- model

class Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], 1))


class UNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        w = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet34(weights=w)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)  # /2, 64
        self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4  # /4 64, /8 128, /16 256, /32 512
        self.full = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.u4 = Up(512, 256, 256)
        self.u3 = Up(256, 128, 128)
        self.u2 = Up(128, 64, 64)
        self.u1 = Up(64, 64, 64)
        self.u0 = Up(64, 32, 32)
        self.head = nn.Conv2d(32, 3, 1)

    def forward(self, x):
        f0 = self.full(x)
        s = self.stem(x)
        e1 = self.l1(self.pool(s))
        e2 = self.l2(e1)
        e3 = self.l3(e2)
        e4 = self.l4(e3)
        d = self.u4(e4, e3)
        d = self.u3(d, e2)
        d = self.u2(d, e1)
        d = self.u1(d, s)
        d = self.u0(d, f0)
        return self.head(d)


def normalize(x):
    return (x - MEAN.to(x.device)) / STD.to(x.device)


# --------------------------------------------------------------------------- training

def train(holdout, out, iters, batch, seed=0):
    torch.manual_seed(seed)
    grp = common.groups()
    frames = [f for f in common.train_frames() if grp[f] not in holdout]
    print("training on", len(frames), "frames; holdout", sorted(holdout), flush=True)
    items = build_cache(frames)
    sampler = Sampler(items, seed)
    luts = palette_luts()
    rng = random.Random(seed + 1)
    model = UNet().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=4e-4, total_steps=iters, pct_start=0.05)
    cw = torch.tensor([0.5, 1.0, 4.0], device=DEVICE)
    t0 = time.time()
    model.train()
    for it in range(iters):
        x, y, mods = sampler.batch(batch)
        x = color_augment(x.to(DEVICE), mods, luts, rng)
        y = y.to(DEVICE)
        with torch.autocast(DEVICE.type, dtype=torch.bfloat16, enabled=DEVICE.type == "mps"):
            logits = model(normalize(x))
        loss = F.cross_entropy(logits.float(), y, weight=cw)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if it % 100 == 0 or it == iters - 1:
            print("iter %d loss %.4f  %.1fs" % (it, loss.item(), time.time() - t0), flush=True)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save({"state": model.state_dict(), "holdout": sorted(holdout), "iters": iters}, out)
    print("saved", out)


# --------------------------------------------------------------------------- inference

def load_model(path):
    m = UNet(pretrained=False)
    m.load_state_dict(torch.load(path, map_location="cpu")["state"])
    return m.to(DEVICE).eval()


@torch.no_grad()
def predict_probs(models, arr, mod):
    """arr: working-scale HxWx3 uint8. Returns HxWx3 float probs (avg over models and h-flip)."""
    h, w = arr.shape[:2]
    ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32
    x = torch.from_numpy(np.pad(arr, ((0, ph), (0, pw), (0, 0)))).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    x = x.to(DEVICE)
    xn = normalize(x)
    acc = 0
    for m in models:
        acc = acc + F.softmax(m(xn), 1)
        acc = acc + F.softmax(m(xn.flip(3)), 1).flip(3)
    p = (acc / (2 * len(models)))[0, :, :h, :w].permute(1, 2, 0).cpu().numpy()
    return p


def region_polygon(region_mask, inv_scale, max_vertices=8):
    cnts, _ = cv2.findContours(region_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    eps = 0.01 * peri
    approx = cv2.approxPolyDP(hull, eps, True)
    while len(approx) > max_vertices:
        eps *= 1.3
        approx = cv2.approxPolyDP(hull, eps, True)
    if len(approx) < 3:
        return None
    pts = approx[:, 0, :].astype(np.float64)
    pts = (pts + 0.5) * inv_scale
    return [[float(x), float(y)] for x, y in pts]


def regions_from_probs(p, mask, min_frac=0.12):
    """p: HxWx3 probs, mask: HxW bool non-black. Returns label image (0 = none)."""
    interior = (p[..., 1] > p[..., 2]) & (p[..., 1] > p[..., 0]) & mask
    interior = ndimage.binary_opening(interior, iterations=1)
    lab, n = ndimage.label(interior)
    if n == 0:
        return lab
    sizes = ndimage.sum(np.ones_like(lab), lab, np.arange(1, n + 1))
    med = np.median(sizes[sizes >= 0.3 * sizes.max()]) if n > 0 else 0
    keep = np.zeros(n + 1, bool)
    keep[1:] = sizes >= max(30, min_frac * med)
    lab = np.where(keep[lab], lab, 0)
    # assign every non-black pixel to its nearest kept interior component
    _, (iy, ix) = ndimage.distance_transform_edt(lab == 0, return_indices=True)
    full = lab[iy, ix]
    full[~mask] = 0
    return full


TARGET_AREA = 3000      # desired median module area (px) at processing scale
MAX_UPSCALE = 4.0
MAX_PIXELS = 6.0e6


def _labels_at(models, full, scale, mod):
    h, w = full.shape[:2]
    arr = cv2.resize(full, (max(32, round(w * scale)), max(32, round(h * scale))),
                     interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    mask = common.nonblack_mask(arr)
    mask = ndimage.binary_opening(mask, iterations=1)
    p = predict_probs(models, arr, mod)
    return regions_from_probs(p, mask), arr


def _split_merged(lab):
    """Split regions that are ~k times the typical module area into an n1 x n2 grid."""
    ids = np.arange(1, lab.max() + 1)
    if len(ids) < 3:
        return lab
    areas = np.bincount(lab.ravel(), minlength=lab.max() + 1)[1:]
    ok = areas >= 30
    if ok.sum() < 3:
        return lab
    rects = {}
    for k in ids[ok]:
        ys, xs = np.nonzero(lab == k)
        rects[k] = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
    dims = np.array([sorted(r[1], reverse=True) for r in rects.values()])
    med_area = np.median(areas[ok])
    a, b = np.median(dims[:, 0]), np.median(dims[:, 1])
    out = lab.copy()
    nxt = lab.max() + 1
    for k in ids[ok]:
        kk = areas[k - 1] / med_area
        if kk < 1.7:
            continue
        (cx, cy), (rw, rh), ang = rects[k]
        best = None
        for ma, mb in ((a, b), (b, a)):  # module long side along rect width, or along rect height
            n1, n2 = max(1, round(rw / ma)), max(1, round(rh / mb))
            err = abs(rw / n1 - ma) / ma + abs(rh / n2 - mb) / mb + abs(n1 * n2 - kk) / kk
            if best is None or err < best[0]:
                best = (err, n1, n2)
        err, n1, n2 = best
        if n1 * n2 < 2 or err > 0.6:
            continue
        ys, xs = np.nonzero(lab == k)
        th = math.radians(ang)
        u = (xs - cx) * math.cos(th) + (ys - cy) * math.sin(th)      # along rect width
        v = -(xs - cx) * math.sin(th) + (ys - cy) * math.cos(th)     # along rect height
        iu = np.clip(((u + rw / 2) / max(rw, 1e-6) * n1).astype(int), 0, n1 - 1)
        iv = np.clip(((v + rh / 2) / max(rh, 1e-6) * n2).astype(int), 0, n2 - 1)
        cell = iu * n2 + iv
        for c in range(n1 * n2):
            sel = cell == c
            if c == 0:
                continue
            out[ys[sel], xs[sel]] = nxt
            nxt += 1
    return out


def _polys_from_labels(lab, inv, offset=(0.0, 0.0)):
    lab = _split_merged(lab)
    polys = []
    for k in range(1, lab.max() + 1):
        rm = lab == k
        if rm.sum() < 30:
            continue
        poly = region_polygon(rm, inv)
        if poly is not None:
            polys.append([[x + offset[0], y + offset[1]] for x, y in poly])
    return polys


def segment(models, img, mod, adaptive=True):
    """img: PIL RGB original. Returns list of polygons in original pixel coordinates.

    If the modules come out very small at the default working scale (distant shots), the
    non-black bounding box is cropped and re-segmented at a larger scale."""
    full = np.asarray(img)
    h, w = full.shape[:2]
    s = common.WORK_SCALE[mod]
    lab, arr = _labels_at(models, full, s, mod)
    sizes = np.bincount(lab.ravel())[1:]
    sizes = sizes[sizes >= 30]
    if adaptive and len(sizes) and np.median(sizes) < TARGET_AREA:
        f = min(MAX_UPSCALE, math.sqrt(TARGET_AREA / np.median(sizes)))
        nb = common.nonblack_mask(full)
        ys, xs = np.nonzero(nb)
        m = 8
        x0, x1 = max(0, xs.min() - m), min(w, xs.max() + m + 1)
        y0, y1 = max(0, ys.min() - m), min(h, ys.max() + m + 1)
        s2 = s * f
        s2 = min(s2, math.sqrt(MAX_PIXELS / ((x1 - x0) * (y1 - y0))))
        if s2 > s * 1.2:
            crop = np.ascontiguousarray(full[y0:y1, x0:x1])
            lab2, arr2 = _labels_at(models, crop, s2, mod)
            inv = np.array([(x1 - x0) / arr2.shape[1], (y1 - y0) / arr2.shape[0]])
            return _polys_from_labels(lab2, inv, (float(x0), float(y0)))
    return _polys_from_labels(lab, np.array([w / arr.shape[1], h / arr.shape[0]]))


# --------------------------------------------------------------------------- evaluation

def evaluate(weights, groups_sel, limit=None):
    import metric
    models = [load_model(w) for w in weights]
    grp = common.groups()
    frames = [f for f in common.train_frames() if grp[f] in groups_sel]
    if limit:
        frames = frames[::max(1, len(frames) // limit)]
    res = {}
    for mod in ("EO", "IR"):
        gt, pr = {}, {}
        anom = [0, 0]
        for fr in frames:
            shapes = common.load_shapes(mod, fr)
            polys = segment(models, common.load_image("train", mod, fr), mod)
            key = mod + "/" + fr
            gt[key] = [{"label": "solar_panel", "points": s["points"]} for s in shapes]
            pr[key] = [{"label": "solar_panel", "points": p} for p in polys]
            # anomaly modules: does some predicted region reach IoU >= 0.5?
            ag = [{"label": "crack", "points": s["points"]} for s in shapes if s["label"] != "solar_panel"]
            if ag:
                sc = metric.score({key: ag}, {key: [{"label": "crack", "points": p} for p in polys]})
                anom[0] += len(ag); anom[1] += len(sc["matches"])
        sc = metric.score(gt, pr)
        ng, npd = sc["sums"]["solar_panel"][:2]
        res[mod] = (sc["classes"]["solar_panel"], ng, npd, anom)
        print("%s  module TIoU %.4f   GT %d  pred %d   anomaly modules matched %d/%d" % (mod, res[mod][0], ng, npd, anom[1], anom[0]), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "evaluate"])
    ap.add_argument("--holdout", default="")
    ap.add_argument("--groups", default="")
    ap.add_argument("--out", default=os.path.join(common.OUT, "seg_full.pt"))
    ap.add_argument("--weights", default="")
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "train":
        train(set(filter(None, a.holdout.split(","))), a.out, a.iters, a.batch)
    else:
        evaluate(a.weights.split(","), set(a.groups.split(",")), a.limit or None)


if __name__ == "__main__":
    main()
