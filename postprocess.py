"""
AI CUP 2026 solar-panel defects - post-processing of the model output (steps 2 and 3 of the final submission).

  step 2  small modules are never cracks:
          every EO 'crack' whose module polygon has a minimum-area-rectangle short side < 100 px -> 'solar_panel'
          (training data: every crack module has short side >= 202 px; small-module sites have no crack labels)
  step 3  colour (inferno pseudo-colour) IR photos - add local bright-spot hotspots:
          a photo is colour if the mean (max - min of B,G,R) over non-black pixels is > 20; it is converted back to a
          0..255 scale by the nearest inferno colour.  For every module: background = 15 px median blur of the module crop
          (pixels outside the module set to the module median), residual = grey - background,
          spot = 99.9th percentile of the residual inside the module eroded by 2 px (needs >= 30 pixels),
          spot_z = (spot - photo median) / (photo MAD + 0.001) over the modules of the same photo.
          The N=100 highest-spot_z modules that are still 'solar_panel' become 'hotspot', at most CAP=2 per photo,
          with the most common hotspot sentence of the colour photos in the input.
  Everything is automatic and applied to every test photo the same way; no labels are used.

Usage:
  python postprocess.py --pred model_output.json --images <folder that contains test/IR/image/...> --out submission.json
  (keys of the JSON look like 'test/IR/image/test_001.jpg'; the image path is <images>/<key>)
"""
import argparse, collections, json, os
from multiprocessing import Pool
os.environ['MPLBACKEND'] = 'agg'      # notebooks (Colab / Kaggle) set a backend this environment may not have
import numpy as np, cv2
from matplotlib import colormaps

LUT = (np.array([colormaps['inferno'](i)[:3] for i in range(256)]) * 255).astype(np.float32)[:, ::-1]   # BGR
K5 = np.ones((5, 5), np.uint8)


def short_side(points):
    (_, _), (w, h), _ = cv2.minAreaRect(np.array(points, np.float32))
    return min(w, h)


def step2_small_crack(D, min_short=100):
    n = 0
    for k, L in D.items():
        if '/EO/' not in k: continue
        for j, s in enumerate(L):
            if s['label'] == 'crack' and short_side(s['points']) < min_short:
                L[j] = dict(label='solar_panel', points=s['points']); n += 1
    return n


def load_grey(path):
    """(grey 0..255, is_colour). Colour photos are mapped back through the inferno colour map."""
    im = cv2.imread(path)
    if im is None: raise FileNotFoundError(path)
    v = im.reshape(-1, 3).astype(np.int16); vis = v.max(1) >= 8
    colour = vis.any() and float((v[vis].max(1) - v[vis].min(1)).mean()) > 20
    if not colour: return cv2.imread(path, 0), False
    f = im.reshape(-1, 3).astype(np.float32); idx = np.empty(len(f), np.uint8)
    for a in range(0, len(f), 16384):
        idx[a:a + 16384] = ((f[a:a + 16384, None, :] - LUT[None]) ** 2).sum(-1).argmin(1)
    g = idx.reshape(im.shape[:2]); g[im.max(2) < 8] = 0
    return g, True


def spot_scores(args):
    """spot_z for every module of one IR photo; None if the photo is grey"""
    key, shapes, path = args
    g, colour = load_grey(path)
    if not colour: return key, None
    sp = []
    for s in shapes:
        p = np.array(s['points'], np.int32); x0, y0 = np.maximum(p.min(0) - 8, 0); x1, y1 = p.max(0) + 9
        c = g[y0:y1, x0:x1]; m = np.zeros(c.shape, np.uint8); cv2.fillPoly(m, [p - [x0, y0]], 1)
        inner = cv2.erode(m, K5)
        if inner.sum() < 30: sp.append(np.nan); continue
        f = c.copy(); f[m == 0] = np.uint8(np.median(c[m > 0]))
        res = c.astype(np.float32) - cv2.medianBlur(f, 15).astype(np.float32)
        sp.append(float(np.percentile(res[inner > 0], 99.9)))
    sp = np.array(sp, float); ok = np.isfinite(sp)
    med = np.median(sp[ok]); mad = np.median(np.abs(sp[ok] - med)) + 1e-3
    return key, [float((x - med) / mad) if np.isfinite(x) else np.nan for x in sp]


def step3_colour_spots(D, root, n_add=100, cap=2, workers=7, ir_paths=None):
    """root: folder so that <root>/<key> is the image, or ir_paths: {key: image path} (used by run_all.py)"""
    jobs = [(k, L, str(ir_paths[k]) if ir_paths else os.path.join(root, k)) for k, L in D.items() if '/IR/' in k]
    with Pool(workers) as pool: Z = dict(pool.map(spot_scores, jobs, chunksize=4))
    colour = [k for k in sorted(Z) if Z[k] is not None]
    reason = collections.Counter(s['reason'] for k in colour for s in D[k] if s['label'] == 'hotspot').most_common(1)[0][0]
    cand = [(z, k, j) for k in colour for j, z in enumerate(Z[k]) if np.isfinite(z)]
    cand.sort(key=lambda t: (-t[0], t[1], t[2]))          # deterministic order (score, then photo, then module)
    per = collections.Counter(); added = []
    for z, k, j in cand:
        if len(added) >= n_add: break
        if D[k][j]['label'] != 'solar_panel' or per[k] >= cap: continue
        D[k][j] = dict(D[k][j], label='hotspot', reason=reason); per[k] += 1; added.append((k, j, z))
    return len(colour), added, reason


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', required=True); ap.add_argument('--images', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--n_add', type=int, default=100); ap.add_argument('--cap', type=int, default=2)
    ap.add_argument('--workers', type=int, default=7)
    a = ap.parse_args()
    D = json.load(open(a.pred, encoding='utf-8'))
    n2 = step2_small_crack(D)
    print(f'step 2: {n2} small-module cracks -> solar_panel', flush=True)
    nc, added, reason = step3_colour_spots(D, a.images, a.n_add, a.cap, a.workers)
    print(f'step 3: {nc} colour IR photos, {len(added)} hotspots added in {len({k for k, _, _ in added})} photos; sentence: {reason}', flush=True)
    json.dump(D, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False)
    cnt = collections.Counter((k.split('/')[1], s['label']) for k, L in D.items() for s in L)
    print('labels now:', dict(cnt), '->', a.out)


if __name__ == '__main__':
    main()
