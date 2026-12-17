"""EO <-> IR registration from the de-identified module masks.

Both frames show the same modules from (roughly) the same viewpoint, but EO is 1920x1080 with a
wider field of view and IR is 640x512. The black-filled masks are matched with a scale search
plus FFT cross-correlation, then refined with module centroids (similarity transform).
"""
import numpy as np
import cv2

DS = 0.25  # EO downscale for the coarse search


def _unused(a, b):
    """Translation (dy, dx) maximising overlap of b placed onto a (both float arrays, same shape)."""
    fa = np.fft.rfft2(a)
    fb = np.fft.rfft2(b)
    c = np.fft.irfft2(fa * np.conj(fb), s=a.shape)
    idx = np.unravel_index(np.argmax(c), c.shape)
    dy, dx = idx
    if dy > a.shape[0] // 2:
        dy -= a.shape[0]
    if dx > a.shape[1] // 2:
        dx -= a.shape[1]
    return dy, dx, c[idx]


def coarse(eo_mask, ir_mask, scales=np.exp(np.linspace(np.log(1.2), np.log(4.5), 40))):
    """Returns (s, tx, ty, score): EO_xy = s * IR_xy + t (full-resolution pixels).
    EO module pixels count +1, EO black pixels -1, outside the EO frame 0."""
    E = cv2.resize(eo_mask.astype(np.float32), None, fx=DS, fy=DS, interpolation=cv2.INTER_AREA)
    H, W = E.shape
    PH, PW = H * 3, W * 3
    ca = np.zeros((PH, PW), np.float32)
    ca[:H, :W] = 2 * E - 1
    fa = np.fft.rfft2(ca)
    best = None
    for s in scales:
        f = s * DS
        I = cv2.resize(ir_mask.astype(np.float32), None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        if I.shape[0] >= PH or I.shape[1] >= PW:
            continue
        cb = np.zeros((PH, PW), np.float32)
        cb[:I.shape[0], :I.shape[1]] = I
        c = np.fft.irfft2(fa * np.conj(np.fft.rfft2(cb)), s=(PH, PW))
        dy, dx = np.unravel_index(np.argmax(c), c.shape)
        val = c[dy, dx]
        if dy > PH // 2:
            dy -= PH
        if dx > PW // 2:
            dx -= PW
        score = val / (I.sum() + 1e-6)
        if best is None or score > best[3]:
            best = (float(s), dx / DS, dy / DS, float(score))
    return best


def similarity_from_pairs(src, dst):
    """Least-squares similarity (scale, rotation, translation) mapping src -> dst (Nx2)."""
    M, _ = cv2.estimateAffinePartial2D(src.astype(np.float32), dst.astype(np.float32), method=cv2.LMEDS)
    return M


def refine(eo_cent, ir_cent, s, tx, ty, iters=3):
    """Match module centroids with the coarse transform and refine a similarity transform.
    Returns 2x3 matrix mapping IR -> EO."""
    M = np.array([[s, 0, tx], [0, s, ty]], np.float64)
    if len(eo_cent) < 3 or len(ir_cent) < 3:
        return M
    for _ in range(iters):
        proj = ir_cent @ M[:, :2].T + M[:, 2]
        d = np.linalg.norm(proj[:, None, :] - eo_cent[None, :, :], axis=2)
        j = d.argmin(1)
        i_back = d.argmin(0)
        mutual = np.array([i_back[j[i]] == i for i in range(len(ir_cent))])
        scale = np.sqrt(abs(np.linalg.det(M[:, :2])))
        ok = mutual & (d[np.arange(len(ir_cent)), j] < 40 * scale / 2.5 + 30)
        if ok.sum() < 3:
            break
        M2 = similarity_from_pairs(ir_cent[ok], eo_cent[j[ok]])
        if M2 is None:
            break
        M = M2
    return M


def ir_to_eo(M, pts):
    pts = np.asarray(pts, np.float64)
    return pts @ M[:, :2].T + M[:, 2]
