"""V16 rectification. warp and frame_lut are verbatim from the archived prepare_local.py."""
import cv2
import numpy as np
from io_utils import V3
from anomaly import quad_of


def frame_lut(gray, image):
    sample = gray[::3, ::3]
    valid = image[::3, ::3].max(axis=2) > 12
    counts = np.bincount(sample[valid], minlength=256)
    midrank = (np.cumsum(counts) - .5 * counts) / max(1, counts.sum())
    return np.rint(255 * midrank).astype('uint8')


def warp(image, polygon):
    # Keep cyclic ordering even for diagonally rotated or clipped modules.
    p = np.float32(polygon)
    quad = quad_of(p)
    if len(np.unique(quad, axis=0)) != 4 or abs(cv2.contourArea(quad)) < 1:
        quad = cv2.boxPoints(cv2.minAreaRect(p))
    center = quad.mean(0)
    quad = quad[np.argsort(np.arctan2(quad[:, 1] - center[1], quad[:, 0] - center[0]))]
    start = np.argmin(quad.sum(1))
    quad = np.roll(quad, -start, axis=0)
    if np.linalg.norm(quad[1] - quad[0]) > np.linalg.norm(quad[3] - quad[0]):
        quad = np.roll(quad, -1, axis=0)
    target = np.float32([[0, 0], [153, 0], [153, 237], [0, 237]])
    matrix = cv2.getPerspectiveTransform(quad, target)
    tile = cv2.warpPerspective(image, matrix, (154, 238), borderMode=cv2.BORDER_REPLICATE)
    return np.ascontiguousarray(tile[7:-7, 7:-7])


def image_lut(image):
    return frame_lut(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), image)


def crop_bytes(image, polygon, modality, lut):
    tile = warp(image, polygon)
    ranked = lut[cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)]
    light = np.round(np.quantile(ranked[::3, ::3], [.1, .5, .9, .99]) / 255., 4)
    content = ranked if modality == 'IR' else tile
    ok, data = cv2.imencode('.jpg', content, [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not ok:
        raise ValueError('Could not encode panel crop')
    return data, light
