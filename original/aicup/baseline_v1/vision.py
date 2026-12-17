"""Image-based module proposals and rectified appearance features."""
import ctypes as ct
import os
import platform
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
LIB = HERE / ".build" / (sys.platform+"-"+platform.machine()) / ("geometry.dylib" if sys.platform == "darwin" else "geometry.so")
NATIVE = None


def build():
    src = HERE / "geometry.cpp"
    if LIB.exists() and LIB.stat().st_mtime_ns >= src.stat().st_mtime_ns:
        return
    LIB.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=LIB.parent) as temp:
        new = Path(temp) / LIB.name
        subprocess.run([os.environ.get("CXX", "c++"), "-O3", "-std=c++17",
                        "-shared", "-fPIC", str(src), "-o", str(new)], check=True)
        os.replace(new, LIB)


def native():
    global NATIVE
    if NATIVE is None:
        NATIVE = ct.CDLL(str(LIB))
        ptr, integer = ct.c_void_p, ct.c_int
        NATIVE.proposals.argtypes = [ptr, integer, integer, integer, ptr, integer]
        NATIVE.proposals.restype = integer
        NATIVE.intersections.argtypes = [ptr, ptr, integer, ptr, ptr, integer, integer, ptr]
        NATIVE.intersections.restype = None
    return NATIVE


def areas(polys):
    return np.array([abs(np.sum((p[:, 0] - p[0, 0]) * np.roll(p[:, 1] - p[0, 1], -1)
                                - (p[:, 1] - p[0, 1]) * np.roll(p[:, 0] - p[0, 0], -1))) / 2
                     for p in polys], dtype=np.float32)


def overlap(subjects, clips):
    """Return intersections and IoUs. Clip polygons are convex CCW proposals."""
    slots = max((len(p) for p in [*subjects, *clips]), default=0)

    def pack(polys):
        coords = np.zeros((len(polys), slots, 2), np.float32)
        lengths = np.array([len(p) for p in polys], np.int32)
        for i, p in enumerate(polys):
            coords[i, :len(p)] = p
        return coords, lengths

    a, na = pack(subjects)
    b, nb = pack(clips)
    inter = np.empty((len(a), len(b)), np.float32)
    native().intersections(a.ctypes.data, na.ctypes.data, len(a), b.ctypes.data,
                           nb.ctypes.data, len(b), slots, inter.ctypes.data)
    sa, sb = areas(subjects), areas(clips)
    inter = np.clip(inter, 0, np.minimum(sa[:, None], sb))
    return inter, inter / np.maximum(sa[:, None] + sb - inter, 1e-6)


def nms(iou, order, threshold):
    suppressed = np.zeros(len(iou), bool)
    keep = []
    for i in order:
        if not suppressed[i]:
            keep.append(i)
            suppressed |= iou[i] > threshold
    return np.asarray(keep, dtype=int)


def proposals(image, modality):
    w, h = image.size
    width = min(w, 960)
    height = round(h * width / w)
    gray = np.asarray(image.convert("L").resize((width, height), Image.Resampling.BILINEAR))
    capacity = 2048
    while True:
        rows = np.zeros((capacity, 15), np.float32)
        count = native().proposals(gray.ctypes.data, width, height, modality == "IR",
                                   rows.ctypes.data, capacity)
        if count >= 0:
            break
        capacity *= 2
    polys, meta = [], []
    scale = np.array([w / width, h / height], np.float32)
    for row in rows[:count]:
        p = row[3:3+2*int(row[0])].reshape(-1, 2).copy()
        span = np.ptp(p, axis=0)
        if min(span) < 5 or max(span) > 8 * min(span):
            continue
        # Restore the one-pixel margin removed before finding connected components.
        center = p.mean(axis=0)
        p = (center + (p - center) * (1 + (2 if row[1] else 0) / span) + 0.5) * scale
        p = np.clip(p, [0, 0], [w-1, h-1]).astype(np.float32)
        polys.append(p)
        meta.append(row[1:3])
    if not polys:
        return [], np.empty((0, 2), np.float32)
    _, iou = overlap(polys, polys)
    keep = nms(iou, range(len(polys)), 0.86)
    polys, meta = [polys[i] for i in keep], np.asarray(meta)[keep]
    extra = grid_proposals(image, polys, meta)
    if extra:
        polys.extend(extra)
        meta = np.vstack([meta, np.tile([5., 1.], (len(extra), 1))])
    return polys, meta


def axis_grids(patch):
    length = patch.shape[1]
    smooth = patch.mean(axis=0)
    offset = min(4, max(2, length//45))
    padded = np.pad(smooth, offset, mode="edge")
    ridge = np.abs(smooth - (padded[:-2*offset]+padded[2*offset:])/2)
    noise = max(2.0, np.median(ridge))
    choices = [(1, 0., np.array([0., 1.]))]
    for count in range(2, min(16, length//13)+1):
        pitch = (length-1) / count
        positions, scores = [], []
        for k in range(1, count):
            window = max(2, int(pitch*.16))
            center = round(pitch*k)
            left, right = max(1, center-window), min(length-1, center+window+1)
            peak = left + int(np.argmax(ridge[left:right]))
            positions.append(peak/(length-1))
            scores.append(ridge[peak]/noise)
        score = float(np.quantile(scores, .25)) if count>2 else float(scores[0])
        if score >= 2:
            choices.append((count, min(10., score), np.array([0., *positions, 1.])))
    return choices


def grid_proposals(image, polys, meta):
    # A single connected island can contain several touching modules. Rectify it,
    # then test regularly spaced seams visible across the entire island.
    gray = image.convert("L")
    sizes = areas(polys)
    extra = []
    for i in np.argsort(-sizes)[:36]:
        if meta[i, 0] > 1 or meta[i, 1] < .85 or len(polys[i]) != 4:
            continue
        if sizes[i] < image.width*image.height*.004:
            continue
        q = np.asarray(sampling_corners(polys[i]), np.float32)
        width = int(min(540, np.linalg.norm(q[1]-q[0])))
        height = int(min(540, np.linalg.norm(q[3]-q[0])))
        if min(width, height) < 16:
            continue
        patch = np.asarray(gray.transform((width, height), Image.Transform.QUAD,
                           tuple(q[[0,3,2,1]].ravel()), Image.Resampling.BILINEAR))
        xgrids, ygrids = axis_grids(patch), axis_grids(patch.T)
        combos = []
        aspect = np.linalg.norm(q[1]-q[0])/max(1., np.linalg.norm(q[3]-q[0]))
        for nx, sx, xs in xgrids:
            for ny, sy, ys in ygrids:
                if nx*ny < 2 or nx*ny > 140:
                    continue
                ratio = aspect*ny/nx
                error = min(abs(np.log(ratio/.60)), abs(np.log(ratio/1.65)))
                if error < .38:
                    value = (sx+sy)/((nx>1)+(ny>1)) - 8*error
                    combos.append((value, xs, ys))
        for _, xs, ys in sorted(combos, key=lambda item: -item[0])[:2]:
            u, v = xs[None, :, None], ys[:, None, None]
            grid = ((1-u)*(1-v)*q[0] + u*(1-v)*q[1] + u*v*q[2] + (1-u)*v*q[3])
            for a, b, c, d in zip(grid[:-1,:-1].reshape(-1,2), grid[:-1,1:].reshape(-1,2),
                                  grid[1:,1:].reshape(-1,2), grid[1:,:-1].reshape(-1,2)):
                extra.append(np.array([a,b,c,d], np.float32))
    return extra


def scene(image):
    small = np.asarray(image.resize((48, 32), Image.Resampling.BOX), dtype=np.float32)
    y = small.mean(axis=2)
    fg = y > 15
    pix = small[fg]
    if not len(pix):
        return np.zeros(10, np.float32)
    return np.array([fg.mean(), *np.percentile(pix.mean(axis=1), [10, 50, 90]) / 255,
                     *pix.mean(axis=0) / 255, np.abs(np.diff(y, axis=0)).mean()/128,
                     np.abs(np.diff(y, axis=1)).mean()/128, pix.std()/128], np.float32)


def sampling_corners(poly):
    # Preserve the dominant axes of the module. Use a bounding box for clipped shapes.
    if len(poly) == 4:
        q = np.roll(poly, -np.argmin(poly.sum(axis=1)), axis=0)
        if q[1, 0] - q[1, 1] < q[-1, 0] - q[-1, 1]:
            q = q[[0, 3, 2, 1]]
        return q
    x, y = poly.min(axis=0)
    xx, yy = poly.max(axis=0)
    return [[x, y], [xx, y], [xx, yy], [x, yy]]


def appearance(image, polys):
    """Vectorized bilinear grid coordinates and nearest pixels on rectified interiors."""
    if not polys:
        return np.empty((0, APPEARANCE_DIM), np.float32)
    rgb = np.asarray(image)
    q = np.asarray([sampling_corners(p) for p in polys], dtype=np.float32)
    axis = np.linspace(0.055, 0.945, 40, dtype=np.float32)
    u, v = axis[None, :, None], axis[:, None, None]
    weights = np.concatenate([(1-u)*(1-v), u*(1-v), u*v, (1-u)*v], axis=2)
    xy = np.einsum("hwk,nkd->nhwd", weights, q).round().astype(int)
    patches = rgb[xy[..., 1].clip(0, rgb.shape[0]-1), xy[..., 0].clip(0, rgb.shape[1]-1)]
    rgbf = patches.astype(np.float32) / 255
    y = 0.299*rgbf[..., 0] + 0.587*rgbf[..., 1] + 0.114*rgbf[..., 2]
    flat = y.reshape(len(y), -1)
    quant = np.quantile(flat, [0, .01, .10, .25, .50, .75, .90, .97, .99, 1], axis=1).T
    mean = flat.mean(axis=1)
    features = [quant, mean[:, None], flat.std(axis=1)[:, None],
                rgbf.mean(axis=(1, 2)), rgbf.std(axis=(1, 2)),
                quant[:, [9, 8, 7, 6]] - quant[:, 4:5]]
    for delta in (.04, .12, .25):
        features.append((flat > quant[:, 4:5]+delta).mean(axis=1)[:, None])
    for step in (1, 3):
        dx = np.abs(y[:, :, step:] - y[:, :, :-step])
        dy = np.abs(y[:, step:] - y[:, :-step])
        for g in (dx, dy):
            features.extend([g.mean(axis=(1, 2))[:, None],
                             np.quantile(g.reshape(len(y), -1), [.9, .99], axis=1).T])
    cells = y.reshape(-1, 4, 10, 4, 10)
    blockmean = cells.mean(axis=(2, 4)).reshape(-1, 16)
    blockmax = cells.max(axis=(2, 4)).reshape(-1, 16)
    features.extend([np.sort(blockmean, axis=1)-mean[:, None], np.sort(blockmax, axis=1)-mean[:, None],
                     blockmean-mean[:, None]])
    return np.column_stack(features).astype(np.float32)


APPEARANCE_DIM = 85


def geometry_features(polys, meta, size):
    if not polys:
        return np.empty((0, 11), np.float32)
    wh = np.asarray(size, np.float32)
    span = np.asarray([np.ptp(p, axis=0) for p in polys]) / wh
    ar = areas(polys) / wh.prod()
    return np.column_stack([meta, np.log(np.maximum(span, 1e-5)), np.log(np.maximum(ar, 1e-8)),
                            ar / np.maximum(span.prod(axis=1), 1e-8),
                            span[:, 0]/np.maximum(span[:, 1], 1e-5),
                            [len(p) for p in polys], np.full(len(ar), np.log1p(len(ar))),
                            [np.any(p[:, 0] < 2) or np.any(p[:, 0] > wh[0]-3) for p in polys],
                            [np.any(p[:, 1] < 2) or np.any(p[:, 1] > wh[1]-3) for p in polys]]).astype(np.float32)


def saliency(image, polys):
    """Measure compact local intensity changes over several panel-relative scales."""
    if not polys:
        return np.empty((0, 20), np.float32)
    gray = image.convert("L")
    tiles = []
    for p in polys:
        q = np.asarray(sampling_corners(p))
        tile = gray.transform((84, 84), Image.Transform.QUAD, tuple(q[[0,3,2,1]].ravel()),
                              Image.Resampling.BILINEAR)
        tiles.append(np.asarray(tile))
    v = np.asarray(tiles, np.float32)/255
    # Suppress single-pixel grid lines before looking for bright contiguous spots.
    mid = v[:, 1:-1, 1:-1]
    low = np.minimum.reduce([mid, v[:, :-2, 1:-1], v[:, 2:, 1:-1],
                             v[:, 1:-1, :-2], v[:, 1:-1, 2:]])
    inner = low[:, 5:-5, 5:-5]
    features = []
    for neighbor in (3, 5):
        a, b = 5-neighbor, 5+neighbor
        views = [low[:, a:a+72, 5:77], low[:, b:b+72, 5:77],
                 low[:, 5:77, a:a+72], low[:, 5:77, b:b+72]]
        residual = inner - sum(views)/4
        flat = residual.reshape(len(v), -1)
        tail = np.quantile(flat, [.01, .10, .50, .90, .99, .995, .999, 1], axis=1).T
        scale = np.maximum(.010, tail[:, 3]-tail[:, 1])
        features.extend([tail[:, [0,1,3,4,5,6,7]], (tail[:, [5,6,7]]-tail[:, [2]])/scale[:,None]])
    return np.column_stack(features).astype(np.float32)
