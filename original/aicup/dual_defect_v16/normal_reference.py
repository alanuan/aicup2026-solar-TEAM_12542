"""Cross-image normal patch memory and camera-relative evidence, without target labels."""
import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# Candidate sources are a shortlist. Take at most one high-confidence normal per
# photo, so a single mostly-normal frame cannot supply the whole reference bank.
def control_indices(table, ix):
    by_frame = {}
    for i in ix:
        f = table.frames[i]
        if f not in by_frame or table.margin[i] < table.margin[by_frame[f]]:
            by_frame[f] = i
    controls = np.array(list(by_frame.values()), dtype=np.int64)
    good = controls[table.margin[controls] < 0]
    if len(good) < 6:
        return np.empty(0, np.int64)
    # Trim uncertain controls without excluding a camera with a shifted logit offset.
    cutoff = np.quantile(table.margin[good], .7)
    return good[table.margin[good] <= cutoff]


def half(frame):
    return hashlib.sha256(('normal-control/' + frame).encode()).digest()[0] % 2


@torch.inference_mode()
def distance(features, ids, controls, view, device):
    reference = torch.as_tensor(np.float32(features[controls, view]), device=device)
    bank = F.normalize(reference.flatten(0, 1), dim=-1).T.contiguous()
    scores = np.empty(len(ids), np.float32)
    for start in range(0, len(ids), 48):
        q = torch.as_tensor(np.float32(features[ids[start:start+48], view]), device=device)
        dist = (1. - (F.normalize(q, dim=-1) @ bank).amax(-1)).clamp_min(0)
        scores[start:start+len(q)] = dist.topk(3, dim=1).values.mean(1).cpu().numpy()
    return scores


def build_memory(tables, work, device):
    features = np.load(work / 'features/vectors.npy', mmap_mode='r')
    result = {}
    version = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:10]
    for table in tables:
        cache = work / f'normal_{version}_{table.name}.npz'
        if cache.exists():
            with np.load(cache) as saved:
                if not np.array_equal(table.ids, saved['ids']):
                    raise ValueError('Normal memory belongs to another table')
                result[table.name] = saved['dist']
            continue
        dist = np.full((len(table.rows), 2), np.nan, np.float32)
        for indices in table.by_group.values():
            ix = np.array(indices, dtype=np.int64)
            bucket = np.array([half(table.frames[i]) for i in ix])
            for side in [0, 1]:
                query = ix[bucket == side]
                controls = control_indices(table, ix[bucket != side])
                if not len(query) or len(controls) < 4:
                    continue
                # Deterministic, uniform frame coverage; exclude all query photos.
                controls = sorted(controls, key=lambda i: table.frames[i])
                positions = np.linspace(0, len(controls)-1, min(len(controls), 64)).astype(int)
                normal_ids = table.ids[np.asarray(controls)[positions]]
                for v in range(2):
                    dist[query, v] = distance(features, table.ids[query], normal_ids, v, device)
        tmp = cache.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, ids=table.ids, dist=dist)
        tmp.replace(cache)
        result[table.name] = dist
    return result


def upper_tail(values, controls, min_range):
    lo, hi = np.quantile(values[controls], [.5, .9])
    return np.clip((values-hi) / max((hi-lo)/1.282, min_range), -4., 4.)


def camera_evidence(table, logits, distances, groups):
    # Score calibration uses only unlabelled controls from the evaluation flight.
    # No per-flight label prevalence or desired output count is used here.
    result = np.zeros((len(table.rows), 2), np.float32)
    for g in groups:
        ix = np.array(table.by_group[g], dtype=np.int64)
        if not len(ix):
            continue
        # Patch distances for each query half were computed against the opposite
        # bank; estimate its reference distribution with other same-half controls.
        sides = np.array([half(table.frames[i]) for i in ix])
        for side in [0, 1]:
            rows = ix[sides == side]
            controls = control_indices(table, rows)
            controls = controls[np.isfinite(distances[controls]).all(1)]
            if len(controls) < 4:
                continue
            for v in range(2):
                head = logits[table.ids, v]
                a = upper_tail(head, controls, .12)[rows]
                b = upper_tail(distances[:, v], controls, .012)[rows]
                # Positive corroboration needs both measurements. A strong result in
                # either stream also protects a module from an unsupported veto.
                result[rows, v] = np.where((a>0)&(b>0), np.minimum(a,b),
                                           np.where((a<0)&(b<0),np.maximum(a,b),0.))
    return result
