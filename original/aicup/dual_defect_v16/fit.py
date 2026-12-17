"""Group-balanced multiple-instance training on real target-module labels."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

FOLDS = (('G01', 'G05', 'G09', 'G12'),
         ('G04', 'G06', 'G10', 'G11'),
         ('G02', 'G03', 'G07', 'G08'))
STEPS = 360
SEED = 1613


class PanelHead(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.register_buffer('photo_mean', torch.zeros(16))
        self.register_buffer('photo_scale', torch.ones(16))
        self.project = nn.Sequential(nn.Linear(channels, 64), nn.LayerNorm(64), nn.GELU())
        self.patch = nn.Sequential(nn.Dropout(.15), nn.Linear(64, 1))
        self.global_readout = nn.Sequential(nn.Linear(80, 32), nn.GELU(), nn.Dropout(.15), nn.Linear(32, 1))

    def forward(self, tokens, photo):
        h = self.project(tokens)
        logits = self.patch(h).squeeze(-1)
        # The module label applies to the whole crop; only a few patches need show damage.
        local = logits.topk(3, dim=1).values.mean(1)
        photo = ((photo - self.photo_mean) / self.photo_scale).clamp(-4., 4.)
        whole = self.global_readout(torch.cat([h.mean(1), photo], dim=1)).squeeze(-1)
        return .65 * local + .35 * whole, local, whole


def batch_inputs(features, appearance, ids, views, device):
    a = torch.from_numpy(features[ids, views].astype(np.float32)).to(device)
    b = torch.from_numpy(appearance[ids, views]).to(device)
    return a, b


@torch.inference_mode()
def predict(model, features, photo, ids, device):
    model.eval()
    result = np.empty((len(ids), 2), np.float32)
    for view in range(2):
        for start in range(0, len(ids), 192):
            batch = ids[start:start + 192]
            x, aux = batch_inputs(features, photo, batch, view, device)
            result[start:start+len(batch), view] = model(x, aux)[0].cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError('Invalid panel scores.')
    return result


def sample_groups(pool, count, rng):
    groups = list(pool)
    group_draws = rng.integers(len(groups), size=count)
    result = np.empty(count, np.int64)
    for j in np.unique(group_draws):
        mask = group_draws == j
        result[mask] = rng.choice(pool[groups[j]], mask.sum())
    return result


def learn(features, photo, samples, panels, groups, seed, device):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    pool = [defaultdict(list), defaultdict(list)]
    for i, y in samples:
        if panels[i]['group'] in groups:
            pool[y][panels[i]['group']].append(i)
    if not all(pool):
        raise ValueError('Training fold lacks a class')
    fit_ids = np.array([i for side in pool for ids in side.values() for i in ids])
    model = PanelHead(features.shape[-1]).to(device)
    fit_photo = photo[fit_ids].reshape(-1, 16)
    model.photo_mean.copy_(torch.from_numpy(fit_photo.mean(0)))
    model.photo_scale.copy_(torch.from_numpy(fit_photo.std(0).clip(.015)))
    opt = torch.optim.AdamW(model.parameters(), lr=.0008, weight_decay=.025)
    hard = pool[0]
    for step in range(STEPS):
        if step == STEPS // 2:
            # Mine difficult normal modules only from the current fit groups.
            hard = {}
            for group, normal_ids in pool[0].items():
                ids = np.asarray(normal_ids)
                strength = predict(model, features, photo, ids, device).mean(1)
                hard[group] = ids[np.argsort(-strength, kind='stable')[:max(1, len(ids)//5)]]
            for p in opt.param_groups:
                p['lr'] *= .5
        model.train()
        ids = np.concatenate((sample_groups(pool[1], 24, rng),
                              sample_groups(pool[0], 12, rng), sample_groups(hard, 12, rng)))
        view = rng.integers(2, size=len(ids))
        tokens, aux = batch_inputs(features, photo, ids, view, device)
        y = torch.full((48,), .025, device=device)
        y[:24] = .975
        all_logits, local, whole = model(tokens, aux)
        loss = (F.binary_cross_entropy_with_logits(all_logits, y) +
                .15 * F.binary_cross_entropy_with_logits(local, y) +
                .15 * F.binary_cross_entropy_with_logits(whole, y))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.)
        opt.step()
    return model.eval(), {str(y): {g: len(v) for g, v in side.items()} for y, side in enumerate(pool)}


def split_name(folds):
    return ''.join(str(i) for i in folds)


def fit_all(data, work, device):
    features = np.load(work/'features/vectors.npy', mmap_mode='r')
    photo = np.load(work/'features/appearance.npy', mmap_mode='r')
    panels = data['panels']
    if set().union(*map(set, FOLDS)) != set(data['groups'].values()):
        raise ValueError('Flight partition and manifest disagree')
    paths = {}
    for mod in ('EO', 'IR'):
        samples = [(i,y) for i,y in data['samples'] if panels[i]['mod'] == mod]
        eval_ids = {r['image'] for table, rows in data['tables'].items()
                    if table.startswith(mod) and not table.endswith('_test') for r in rows}
        test_ids = {r['image'] for r in data['tables'][mod+'_test']}
        for count in (1, 2, 3):
            for folds in combinations(range(3), count):
                name = f'{mod}_{split_name(folds)}'
                path = work/(name + '_scores.npz')
                paths[mod, folds] = path
                checkpoint = work/(name + '_head.pt')
                if path.exists() and checkpoint.exists():
                    continue
                groups = set().union(*(set(FOLDS[k]) for k in folds))
                target = sorted(test_ids if count == 3 else (i for i in eval_ids if panels[i]['group'] not in groups))
                assert not {panels[i]['group'] for i in target} & groups
                model, counts = learn(features, photo, samples, panels, groups, SEED + int(split_name(folds)), device)
                ids = np.asarray(target, dtype=np.int64)
                values = predict(model, features, photo, ids, device)
                payload = dict(state={k:v.detach().cpu() for k,v in model.state_dict().items()},
                               channels=features.shape[-1], encoder_dir=work.name, mod=mod,
                               groups=sorted(groups), samples=counts, steps=STEPS, seed=SEED+int(split_name(folds)))
                tmp = checkpoint.with_suffix('.tmp')
                torch.save(payload, tmp)
                tmp.replace(checkpoint)
                tmp_scores = path.with_suffix('.tmp.npz')
                np.savez_compressed(tmp_scores, ids=ids, logits=values)
                tmp_scores.replace(path)
                print('Fitted', name, 'on', len(groups), 'groups, scored', len(ids), 'panels', flush=True)
    return paths
