"""Compare panel appearance to confident V13 decisions in *other* photos at inference."""
import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def gallery(table, source, positive):
    # Equal maximum exposure per photo; support labels are model decisions.
    eligible = [i for i in source if (table.margin[i] >= 0 if positive else table.margin[i] < -1.)]
    if positive and eligible:
        bar = np.quantile(table.margin[eligible], .35)
        eligible = [i for i in eligible if table.margin[i] >= bar]
    by_frame = {}
    for i in sorted(eligible, key=lambda j: -table.margin[j]):
        by_frame.setdefault(table.frames[i], []).append(i)
    if len(by_frame) < 3:
        return []
    # For normal references include the harder negative and a lower-scoring one.
    chosen = [i for ix in by_frame.values() for i in (ix[:1] if positive else sorted({ix[0], ix[-1]}))]
    return sorted(chosen, key=lambda i: hashlib.sha256(f'{table.frames[i]}/{table.rows[i]["k"]}'.encode()).digest())[:96]


@torch.inference_mode()
def nearest_three(queries, support, device):
    bank = torch.as_tensor(support, device=device, dtype=torch.float32).reshape(-1, 6, 4, support.shape[-1])
    # Same rectification has a 180-degree or mirror ambiguity.
    banks = [F.normalize(b.flatten(1, 2), dim=-1).transpose(0, 1).contiguous()
             for b in (bank, bank.flip([1]), bank.flip([2]), bank.flip([1, 2]))]
    q = F.normalize(torch.as_tensor(queries, device=device, dtype=torch.float32), dim=-1)
    distance = None
    for b in banks:
        cosine = torch.bmm(q.transpose(0, 1), b.transpose(1, 2)).permute(1, 2, 0)
        difference = (1.-cosine).clamp_min(0)
        # Match the entire panel and the least similar interior patches.
        mismatch = .5*(difference.mean(-1) + difference.topk(4, dim=-1).values.mean(-1))
        distance = mismatch if distance is None else torch.minimum(distance, mismatch)
    return distance.topk(3, largest=False).values.mean(1).cpu().numpy()


def image_votes(table, features, work, device, *, buckets=2):
    code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:10]
    cache = work / f'neighbors_{code_hash}_{table.name}_{buckets}.npz'
    if cache.exists():
        with np.load(cache) as saved:
            if not np.array_equal(table.ids, saved['ids']):
                raise ValueError('Image neighbor cache does not align with this table')
            return saved['votes']
    votes = np.zeros((len(table.ids), 2), np.float32)
    for ix in table.by_group.values():
        ix = np.asarray(ix, dtype=np.int64)
        parts = np.array([int.from_bytes(hashlib.sha256(('appearance/'+table.frames[i]).encode()).digest()[:2],
                                         'big') % buckets for i in ix])
        for part in range(buckets):
            query = ix[parts == part]
            source = ix[parts == (part + 1) % buckets]
            positive = gallery(table, source, True)
            negative = gallery(table, source, False)
            if min(len(positive), len(negative)) < 3:
                continue
            for view in range(2):
                a = features[table.ids[positive],view]
                b = features[table.ids[negative],view]
                for start in range(0, len(query), 64):
                    rows = query[start:start+64]
                    batch = features[table.ids[rows],view]
                    near_pos = nearest_three(batch, a, device)
                    near_neg = nearest_three(batch, b, device)
                    votes[rows, view] = np.clip(2.5*np.log((near_neg+.015)/(near_pos+.015)), -4., 4.)
    tmp = cache.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, ids=table.ids, votes=votes)
    tmp.replace(cache)
    return votes
