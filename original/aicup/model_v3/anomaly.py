"""Per-module anomaly features that transfer to unseen sites.

Idea: inside one frame most modules are normal. Each module is rectified to a canonical size,
described by pretrained ResNet patch features, and compared with the patches of all *other*
modules of the same frame (PatchCore-style nearest-neighbour distance). Scores are normalised
within the frame, so a new camera palette or panel type changes the reference too. A small
supervised model calibrated on the training labels turns the features into a probability.
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
RECT = {"EO": (96, 160), "IR": (64, 104)}  # (w, h) of rectified module, long side vertical
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

_backbone = None


def backbone():
    global _backbone
    if _backbone is None:
        r = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        r.eval().to(DEVICE)
        _backbone = r
    return _backbone


def order_quad(pts):
    pts = np.asarray(pts, np.float32)
    s = pts.sum(1); d = pts[:, 0] - pts[:, 1]
    return np.array([pts[s.argmin()], pts[d.argmax()], pts[s.argmax()], pts[d.argmin()]], np.float32)  # tl, tr, br, bl


def quad_of(poly):
    p = np.asarray(poly, np.float32)
    if len(p) == 4:
        return order_quad(p)
    if len(p) > 4:
        hull = cv2.convexHull(p)
        peri = cv2.arcLength(hull, True)
        for f in (0.02, 0.04, 0.06, 0.1):
            a = cv2.approxPolyDP(hull, f * peri, True)
            if len(a) == 4:
                return order_quad(a[:, 0])
    return order_quad(cv2.boxPoints(cv2.minAreaRect(p)))


def rectify(arr, poly, mod):
    """Warp module to canonical (w,h) with the long side vertical. arr: HxWx3 uint8."""
    w, h = RECT[mod]
    q = quad_of(poly)
    top = np.linalg.norm(q[1] - q[0]); left = np.linalg.norm(q[3] - q[0])
    if top > left:  # landscape -> rotate corner order so long side is vertical
        q = np.array([q[1], q[2], q[3], q[0]], np.float32)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    H = cv2.getPerspectiveTransform(q, dst)
    return cv2.warpPerspective(arr, H, (w, h), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


def to_gray(arr):
    return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)


@torch.no_grad()
def patch_features(crops):
    """crops: N x h x w x 3 uint8 -> N x P x C L2-normalised patch descriptors."""
    m = backbone()
    x = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).float().div(255).to(DEVICE)
    x = (x - MEAN.to(DEVICE)) / STD.to(DEVICE)
    x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
    f1 = m.layer1(x)
    f2 = m.layer2(f1)
    f3 = m.layer3(f2)
    f3u = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
    f = torch.cat([f2, f3u], 1)
    f = F.avg_pool2d(f, 3, 1, 1)
    n, c, hh, ww = f.shape
    f = f.permute(0, 2, 3, 1).reshape(n, hh * ww, c)
    return F.normalize(f, dim=2), (hh, ww)


@torch.no_grad()
def nn_distances(feats, bank_max=16000, seed=0):
    """feats: N x P x C. For each patch: distance to the closest patch of any OTHER module."""
    n, p, c = feats.shape
    if n < 2:
        return torch.zeros(n, p)
    flat = feats.reshape(n * p, c)
    owner = torch.arange(n, device=feats.device).repeat_interleave(p)
    if n * p > bank_max:
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(n * p, generator=g)[:bank_max].to(feats.device)
        bank, bown = flat[idx], owner[idx]
    else:
        bank, bown = flat, owner
    out = torch.empty(n * p, device=feats.device)
    for s in range(0, n * p, 4096):
        q = flat[s:s + 4096]
        d = torch.cdist(q, bank)
        same = owner[s:s + 4096, None] == bown[None, :]
        d = d.masked_fill(same, float("inf"))
        out[s:s + 4096] = d.min(1).values
    return out.reshape(n, p).cpu()


def robust_z(v):
    v = np.asarray(v, np.float64)
    med = np.median(v)
    mad = np.median(np.abs(v - med)) * 1.4826 + 1e-6
    return (v - med) / mad


TEMPLATE_RECT = {"EO": (128, 208), "IR": (64, 104)}


def template_residual(arr, polys, mod):
    """Rectify all modules (grey), align flips to a frame median template, return residual stats.

    Grid lines, junction boxes and other structure shared by every module cancel out; what is
    left are module-specific blobs (white chips, dark stains, hot spots)."""
    w, h = TEMPLATE_RECT[mod]
    g = to_gray(arr) if arr.ndim == 3 else arr
    crops = []
    for p in polys:
        q = quad_of(p)
        top = np.linalg.norm(q[1] - q[0]); left = np.linalg.norm(q[3] - q[0])
        if top > left:
            q = np.array([q[1], q[2], q[3], q[0]], np.float32)
        dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
        H = cv2.getPerspectiveTransform(q, dst)
        crops.append(cv2.warpPerspective(g, H, (w, h), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE).astype(np.float32))
    C = np.stack(crops)
    C = C - np.median(C.reshape(len(C), -1), 1)[:, None, None]
    m = 4 if mod == "IR" else 6
    core = (slice(m, h - m), slice(m, w - m))
    if len(C) >= 3:
        T = np.median(C, 0)
        for _ in range(2):
            al = []
            for c in C:
                opts = [c, c[:, ::-1], c[::-1, :], c[::-1, ::-1]]
                errs = [np.abs(o - T)[core].mean() for o in opts]
                al.append(opts[int(np.argmin(errs))])
            C = np.stack(al)
            T = np.median(C, 0)
        R = C - T
    else:
        R = C - np.median(C, (1, 2), keepdims=True)
    R = R[:, core[0], core[1]]
    scale = np.median(np.abs(R)) * 1.4826 + 1.0
    R = R / scale
    k = np.ones((3, 3), np.uint8)
    pos = np.stack([cv2.morphologyEx(np.maximum(r, 0), cv2.MORPH_OPEN, k) for r in R])
    neg = np.stack([cv2.morphologyEx(np.maximum(-r, 0), cv2.MORPH_OPEN, k) for r in R])
    pos_b = np.stack([cv2.GaussianBlur(r, (0, 0), 2) for r in pos])
    neg_b = np.stack([cv2.GaussianBlur(r, (0, 0), 2) for r in neg])
    n = len(R)
    flat = lambda a: a.reshape(n, -1)
    feats = np.stack([
        flat(pos_b).max(1), flat(neg_b).max(1),
        (flat(pos) > 4).mean(1), (flat(neg) > 4).mean(1),
        (flat(pos) > 8).mean(1),
        np.abs(flat(R)).mean(1),
    ], 1)
    return feats, R


TEMPLATE_NAMES = ["res_pos_max", "res_neg_max", "res_pos_area4", "res_neg_area4", "res_pos_area8", "res_abs_mean"]

BLOB_RECT = {"EO": (176, 288), "IR": (64, 104)}


def blob_features(arr, polys, mod):
    """Compact bright / dark blobs wider than the grid lines (white chips, cracks, stains, hot cells).

    Opening with a small ellipse removes thin bright lines (busbars, frames); subtracting a large
    median background leaves blobs. Values are normalised by the frame-wide noise level."""
    w, h = BLOB_RECT[mod]
    g = to_gray(arr) if arr.ndim == 3 else arr
    r_small = 3 if mod == "EO" else 1
    ks = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_small + 1, 2 * r_small + 1))
    pos_maps, neg_maps = [], []
    for p in polys:
        q = quad_of(p)
        top = np.linalg.norm(q[1] - q[0]); left = np.linalg.norm(q[3] - q[0])
        if top > left:
            q = np.array([q[1], q[2], q[3], q[0]], np.float32)
        dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
        H = cv2.getPerspectiveTransform(q, dst)
        c = cv2.warpPerspective(g, H, (w, h), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
        bg = cv2.medianBlur(c, 31 if mod == "EO" else 15).astype(np.float32)
        op = cv2.morphologyEx(c, cv2.MORPH_OPEN, ks).astype(np.float32)   # bright blobs survive
        cl = cv2.morphologyEx(c, cv2.MORPH_CLOSE, ks).astype(np.float32)  # dark blobs survive
        m = 10 if mod == "EO" else 4
        pos_maps.append(np.maximum(op - bg, 0)[m:-m, m:-m])
        neg_maps.append(np.maximum(bg - cl, 0)[m:-m, m:-m])
    P = np.stack(pos_maps); N = np.stack(neg_maps)
    noise = np.median(np.abs(np.concatenate([P.ravel(), N.ravel()]))) * 1.4826 + 1.0
    P /= noise; N /= noise
    n = len(P)
    Pb = np.stack([cv2.GaussianBlur(x, (0, 0), 1.5) for x in P]).reshape(n, -1)
    Nb = np.stack([cv2.GaussianBlur(x, (0, 0), 1.5) for x in N]).reshape(n, -1)
    feats = np.stack([Pb.max(1), Nb.max(1), (Pb > 6).mean(1), (Nb > 6).mean(1),
                      np.sort(Pb, 1)[:, -20:].mean(1), np.sort(Nb, 1)[:, -20:].mean(1)], 1)
    return feats


BLOB_NAMES = ["blob_pos_max", "blob_neg_max", "blob_pos_area", "blob_neg_area", "blob_pos_top", "blob_neg_top"]


FEATURE_NAMES = None


def frame_features(arr, polys, mod):
    """arr: full-res HxWx3 uint8; polys: list of point lists. Returns (N x F array, names, maps)."""
    if mod == "IR":
        g = to_gray(arr)
        arr = np.repeat(g[..., None], 3, 2)
    crops = [rectify(arr, p, mod) for p in polys]
    if not crops:
        return np.zeros((0, 0)), [], None
    feats, (hh, ww) = patch_features(crops)
    d = nn_distances(feats).numpy()  # N x P
    dmap = d.reshape(len(crops), hh, ww)
    inner = dmap[:, 1:-1, 1:-1].reshape(len(crops), -1)  # ignore frame border patches
    top = np.sort(inner, 1)[:, ::-1]
    s_max = top[:, 0]; s_top5 = top[:, :5].mean(1); s_mean = inner.mean(1)
    gray = np.stack([to_gray(c).astype(np.float32) for c in crops])  # N x h x w
    gin = gray[:, 4:-4, 4:-4].reshape(len(crops), -1)
    med = np.median(gin, 1)
    p99 = np.percentile(gin, 99.5, 1); p01 = np.percentile(gin, 0.5, 1)
    fstd = np.median(np.abs(gin - med[:, None]), 1) * 1.4826 + 1
    frame_scale = np.median(fstd) + 1e-6
    hot_excess = (p99 - med) / frame_scale
    cold_excess = (med - p01) / frame_scale
    # bright-blob area: pixels > module median + 4 frame-sigma
    bright_area = (gin > (med[:, None] + 4 * frame_scale)).mean(1)
    # column/row-band structure (bypass-diode substrings show up as bright thirds)
    h, w = gray.shape[1:]
    thirds = np.stack([gray[:, :, i * w // 3:(i + 1) * w // 3].mean((1, 2)) for i in range(3)], 1)
    band = (thirds.max(1) - np.median(thirds, 1)) / frame_scale
    rel_mean = robust_z(med)
    n = len(crops)
    names = ["nn_max", "nn_top5", "nn_mean", "nn_max_z", "nn_top5_z", "nn_mean_z", "nn_max_rank",
             "hot_excess", "cold_excess", "hot_excess_z", "bright_area", "band", "rel_mean", "n_modules"]
    rank = (np.argsort(np.argsort(-s_top5)) / max(n - 1, 1))
    F_ = np.stack([s_max, s_top5, s_mean, robust_z(s_max), robust_z(s_top5), robust_z(s_mean), rank,
                   hot_excess, cold_excess, robust_z(hot_excess), bright_area, band, rel_mean,
                   np.full(n, np.log(n))], 1)
    tf, _ = template_residual(arr, polys, mod)
    tz = np.stack([robust_z(tf[:, i]) for i in range(tf.shape[1])], 1)
    F_ = np.concatenate([F_, tf, tz], 1)
    names = names + TEMPLATE_NAMES + [x + "_z" for x in TEMPLATE_NAMES]
    bf = blob_features(arr, polys, mod)
    bz = np.stack([robust_z(bf[:, i]) for i in range(bf.shape[1])], 1)
    F_ = np.concatenate([F_, bf, bz], 1)
    names = names + BLOB_NAMES + [x + "_z" for x in BLOB_NAMES]
    return F_, names, dmap
