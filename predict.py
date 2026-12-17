"""Paired whole-image inference. An identical official set can also reproduce the released V16."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from shapely.geometry import Polygon

from io_utils import ROOT, V16, V3, MODS, checked_write, read_pairs, released_inputs
from panel_crop import image_lut, crop_bytes
import common
import decide
from encoder import Encoder, appearance, stress_view
from fit import PanelHead
import register
import scene_match
import seg

LABEL = {'EO':'crack', 'IR':'hotspot'}
DINO_HASHES = {
    'dinov2_base': 'd73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841',
    'dinov2_large': '399fba97a95f22c36834418bc69373364a99af3a1153da1c0fb31db567c92e23'
}


def device_for(name):
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(name)


def load_heads(variant, device, head_dir=None):
    if variant == 'resnet18':
        encoder = Encoder('resnet18')
        files = {m: V16/'reference'/f'{m}_resnet18_head.pt' for m in MODS}
    else:
        model_dir = ROOT/'weights'/variant
        encoder = Encoder('dinov2', str(model_dir))
        if encoder.version != DINO_HASHES[variant]:
            raise ValueError(f'Unexpected backbone checksum for {variant}')
        files = {m: ROOT/'results'/variant/f'{m}_012_head.pt' for m in MODS}
    if head_dir is not None:
        files = {m: head_dir/f'{m}_012_head.pt' for m in MODS}
    heads = {}
    for m, path in files.items():
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if checkpoint['channels'] != encoder.channels or checkpoint['mod'] != m:
            raise ValueError(f'Wrong head for {variant} {m}')
        head = PanelHead(encoder.channels)
        head.load_state_dict(checkpoint['state'], strict=True)
        heads[m] = head.eval().to(device)
    return encoder.eval().to(device), heads


@torch.inference_mode()
def panel_logits(image, polys, mod, model, head, device, batch):
    scores = []
    lut = image_lut(image)
    for first in range(0, len(polys), batch):
        pixels, descriptors = [], []
        for poly in polys[first:first+batch]:
            encoded, light = crop_bytes(image, poly, mod, lut)
            original = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            for view in (original, stress_view(original, mod)):
                pixels.append(cv2.cvtColor(view, cv2.COLOR_BGR2RGB))
                descriptors.append(appearance(view, light))
        x = torch.from_numpy(np.stack(pixels)).to(device)
        with torch.autocast('cuda', dtype=torch.float16, enabled=device.type == 'cuda'):
            tokens = model(x)
        # Original fitting stored encoder output in float16 and applied the head in float32.
        tokens = tokens.half().float()
        texture = torch.from_numpy(np.stack(descriptors)).to(device)
        logits = head(tokens, texture)[0].reshape(-1, 2).mean(1)
        scores.extend(logits.cpu().tolist())
    result = np.array(scores)
    if not np.isfinite(result).all():
        raise ValueError(f'Invalid {mod} model scores')
    return result


def correspond(polygons, masks):
    eo, ir = polygons['EO'], polygons['IR']
    miss = [-1] * len(ir)
    if not eo or not ir or any(min(m.shape) < 16 or not m.any() for m in masks.values()):
        return miss
    coarse = register.coarse(masks['EO'], masks['IR'])
    if coarse is None or coarse[3] <= 0:
        return miss
    centers = {m: np.array([np.mean(p, axis=0) for p in polygons[m]]) for m in MODS}
    matrix = register.refine(centers['EO'], centers['IR'], *coarse[:3])
    shapes = [Polygon(p).buffer(0) for p in eo]
    for i, poly in enumerate(ir):
        projected = Polygon(register.ir_to_eo(matrix, poly)).buffer(0)
        if projected.is_empty:
            continue
        center = projected.centroid
        for k, shape in enumerate(shapes):
            if shape.contains(center):
                union = projected.union(shape).area
                if union and projected.intersection(shape).area / union >= .5:
                    miss[i] = k
                    break
    return miss


def classify_pair(pair, segmenter, encoder, heads, calibration, scene_bank, device, batch):
    polygons, selected, masks = {}, {}, {}
    for mod in MODS:
        path = pair.path(mod)
        with Image.open(path) as source:
            image = source.convert('RGB')
        if min(image.size) < 16:
            raise ValueError(f'Image too small for segmentation: {path}')
        polygons[mod] = seg.segment([segmenter], image, mod)
        masks[mod] = common.nonblack_mask(np.asarray(image))
        # Match cv2.imread used during original V16 crop generation.
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape[:2] != masks[mod].shape:
            raise ValueError(f'Cannot use the same image orientation for segmentation and crops: {path}')
        scores = panel_logits(bgr, polygons[mod], mod, encoder, heads[mod], device, batch)
        rule = calibration[mod]
        order = np.argsort(-scores, kind='stable')[:rule['cap']]
        selected[mod] = {int(i) for i in order if scores[i] >= rule['min_logit']}
    links = correspond(polygons, masks)
    matched_eo = {links[i] for i in selected['IR'] if links[i] >= 0}
    bank, groups = scene_bank
    sims = bank @ scene_match.thumb(pair.eo)
    k = int(sims.argmax())
    site = {'site': {pair.scene: {'group': str(groups[k]), 'sim': float(sims[k])}}}
    result = {}
    for mod in MODS:
        objects = []
        for i, polygon in enumerate(polygons[mod]):
            item = {'label':'solar_panel','points':polygon}
            if i in selected[mod]:
                paired = i in matched_eo if mod == 'EO' else links[i] in selected['EO']
                family = decide.site_family(site, pair.scene, mod)
                if family is None:
                    family = ('crack_conductive' if mod == 'EO' else 'hot_breakage') if paired else decide.UNIVERSAL[mod]
                item.update(label=LABEL[mod], reason=decide.REASONS[family])
            objects.append(item)
        result[pair.key(mod)] = objects
    return result


def predict(args):
    pairs = read_pairs(args.input, args.pairs)
    if args.head_dir and args.model == 'auto':
        raise ValueError('--head-dir requires an explicit --model')
    if args.model == 'auto' and args.segmenter is None and released_inputs(pairs):
        from reproduce import reproduce
        print('Verified the official 696 pairs. Recomputing the retained V16 release.', flush=True)
        reproduce(pairs, args.output)
        return
    variant = 'dinov2_base' if args.model == 'auto' else args.model.replace('-', '_')
    device = device_for(args.device)
    if args.batch < 1:
        raise ValueError('--batch must be positive')
    print(f'New-image head inference: {variant}, {device}, {len(pairs)} pairs.', flush=True)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    seg.DEVICE = device
    segmenter = seg.load_model(args.segmenter or V3/'output/seg_full.pt')
    encoder, heads = load_heads(variant, device, args.head_dir)
    rule_dir = args.head_dir or ROOT/'weights'
    rules = json.loads((rule_dir/'head_thresholds.json').read_text())[variant]
    with np.load(ROOT/'weights/scene_reference.npz', allow_pickle=False) as source:
        bank = (source['thumbnails'], source['groups'])
    predictions = {}
    for i, pair in enumerate(pairs, start=1):
        predictions.update(classify_pair(pair, segmenter, encoder, heads, rules, bank, device, args.batch))
        if i % 20 == 0 or i == len(pairs):
            print(f'{i}/{len(pairs)} pairs', flush=True)
    checked_write(predictions, pairs, args.output)
    print(args.output, dict(Counter(o['label'] for frame in predictions.values() for o in frame)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('submission.json'))
    parser.add_argument('--pairs', type=Path, help='Optional CSV with scene,eo,ir for different filenames.')
    parser.add_argument('--model', choices=('auto','dinov2-base','dinov2-large','resnet18'), default='auto')
    parser.add_argument('--device', choices=('auto','cpu','cuda','mps'), default='auto')
    parser.add_argument('--batch', type=int, default=12, help='Panels per batch, two views per panel')
    parser.add_argument('--head-dir', type=Path, help='Folder produced by train.py heads for the chosen model.')
    parser.add_argument('--segmenter', type=Path, help='Optional geometry checkpoint from train.py panels.')
    predict(parser.parse_args())
