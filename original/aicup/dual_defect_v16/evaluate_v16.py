"""Compare three fixed review policies by flight. Outer-test labels never choose its policy."""
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from encoder import ASSETS, STYLE_VIEWS
from fit import FOLDS
from metric import image_class_sums, match_pairs, to_polygon
from normal_reference import build_memory, camera_evidence
from visual_neighbors import image_votes
from calibrate import learn_gain

POLICIES = ('v13', 'same_count', 'bounded', 'threshold', 'camera_vote', 'camera_rank', 'neighbors', 'stable_neighbors', 'learned_neighbors')
VIEWS = (*STYLE_VIEWS, 'paired')
CLASSES = {'EO': 'crack', 'IR': 'hotspot'}
DEFAULT = 'v13'  # IR_pred uses V2 as its relative comparison.


def metrics(sums):
    gt, n, hits, coverage, precision = sums
    recall = coverage / max(1, gt)
    prec = precision / max(1, n)
    return dict(gt=int(gt), tp=int(hits), fp=int(n-hits), fn=int(gt-hits),
                score=float(2*recall*prec/(recall+prec)) if recall+prec else 0.)


def summarize(counts):
    return dict(all=metrics(np.sum(list(counts.values()), axis=0)),
                groups={g: metrics(v) for g, v in sorted(counts.items())})


class Table:
    def __init__(self, data, name):
        self.name = name
        self.mod = name.split('_')[0]
        self.rows = data['tables'][name]
        self.ids = np.array([r['image'] for r in self.rows])
        self.margin = np.array([r['margin'] for r in self.rows])
        info = [data['panels'][i] for i in self.ids]
        self.frames = [p['frame'] for p in info]
        self.by_group = defaultdict(list)
        for i, p in enumerate(info):
            self.by_group[p['group']].append(i)
        self.gt_by_group = defaultdict(dict)
        if not name.endswith('_test'):
            self.polygons = [to_polygon(r['poly']) for r in self.rows]
            labels = data['truth'][self.mod]
            for f, points in labels.items():
                self.gt_by_group[data['groups'][f]][f] = [to_polygon(p) for p in points]
            if name == 'IR_annot':
                self.positive = [row['poly'] in labels[f] for f, row in zip(self.frames, self.rows)]
                assert sum(self.positive) == sum(map(len, labels.values()))
        self.frame_stats = lru_cache(maxsize=45000)(self._frame_stats)

    def _frame_stats(self, g, f, ix):
        gt = self.gt_by_group[g][f]
        if self.name == 'IR_annot':
            hits = sum(self.positive[i] for i in ix)
            return len(gt), len(ix), hits, hits, hits
        pred = [self.polygons[i] for i in ix]
        if not gt or not pred:
            return len(gt), len(ix), 0, 0., 0.
        hits = len(match_pairs(gt, pred))
        r, p = image_class_sums(gt, pred)
        return len(gt), len(ix), hits, r, p

    def cap_frames(self, indices, scores):
        cap = 2 if self.mod == 'EO' else 8
        seen = Counter()
        kept = []
        for i, value in sorted(zip(indices, scores), key=lambda z: -z[1]):
            f = self.frames[i]
            if seen[f] < cap:
                kept.append((i, value))
                seen[f] += 1
        return kept

    def pick(self, g, values, policy):
        indices = self.by_group[g]
        old = [i for i, m in self.cap_frames(indices, self.margin[indices]) if m >= 0]
        if policy == DEFAULT or not indices:
            return old
        # The encoder's balanced training odds are bounded second opinions.
        # V13 remains the source of the category-specific operating point.
        limit = 7. if policy == 'learned_neighbors' else 4.
        strength = np.clip(values[indices], -limit, limit)
        if not np.isfinite(strength).all():
            raise ValueError(f'Missing {g} scores in {self.name}')
        multiplier = 1. if self.mod == 'EO' else .7
        ranking = self.cap_frames(indices, self.margin[indices] + multiplier * strength)
        if policy in ('same_count', 'camera_rank'):
            return [i for i, _ in ranking[:len(old)]]
        selected = [i for i, s in ranking if s >= 0]
        if policy in ('bounded', 'stable_neighbors'):
            # Limit net additions at an unfamiliar site. No GT count enters this bound.
            return selected[:int(np.ceil(1.25 * len(old)))]
        if policy not in ('threshold', 'camera_vote', 'neighbors', 'learned_neighbors'):
            raise ValueError(f'Unknown policy {policy}')
        return selected

    def measure(self, values, policy, groups):
        counts = {}
        for g in groups:
            by_frame = defaultdict(list)
            for i in self.pick(g, values, policy):
                by_frame[self.frames[i]].append(i)
            per_frame = [self.frame_stats(g, f, tuple(sorted(by_frame[f]))) for f in self.gt_by_group[g]]
            counts[g] = np.sum(per_frame, axis=0)
        return counts


def score_views(logits):
    return dict(native=logits[:, 0], stress=logits[:, 1], paired=logits.mean(1))


def supported(full, sparse):
    return np.sign(full)*np.where(full*sparse > 0, np.minimum(np.abs(full), np.abs(sparse)), 0.)


def evidence_source(policy):
    if policy in ('neighbors', 'stable_neighbors', 'learned_neighbors'):
        return policy
    return 'camera' if policy.startswith('camera_') else 'head'


def calibrated(table, neighbors, gains):
    evidence = neighbors[table.name]
    out = evidence['neighbors'].copy()
    for g, gain in gains.items():
        ix = table.by_group[g]
        out[ix] += gain * evidence['stable_neighbors'][ix]
    return out


def measurements(tables, logits, groups, memory, neighbors, gains):
    out = {}
    for table in tables:
        baseline = table.measure(None, DEFAULT, groups)
        result = {DEFAULT: {view: baseline for view in VIEWS}}
        camera = camera_evidence(table, logits, memory[table.name], groups)
        sources = dict(camera=camera, head=logits[table.ids], **neighbors[table.name],
                       learned_neighbors=calibrated(table, neighbors, gains))
        for policy in POLICIES[1:]:
            values = sources[evidence_source(policy)]
            result[policy] = {view: table.measure(scores, policy, groups)
                              for view, scores in score_views(values).items()}
        out[table.name] = result
    return out


def qualify(results, policy, groups):
    # Require non-decreasing hits, no additional overall/background false alarms
    # and no material collapse on a positive flight, in both camera views.
    margins = []
    for by_policy in results.values():
        for view in VIEWS:
            ref = by_policy[DEFAULT][view]
            trial = by_policy[policy][view]
            base = metrics(np.sum([ref[g] for g in groups], axis=0))
            change = metrics(np.sum([trial[g] for g in groups], axis=0))
            if change['tp'] < base['tp'] or change['fp'] > base['fp'] or change['score'] + 1e-9 < base['score']:
                return None
            positives = [g for g in groups if ref[g][0] > 0]
            negatives = set(groups) - set(positives)
            if sum(trial[g][1] - ref[g][1] for g in negatives) > 0:
                return None
            deltas = [metrics(trial[g])['score'] - metrics(ref[g])['score'] for g in positives]
            if min(deltas, default=0.) < -.03:
                return None
            margins.append(.5*(change['score']-base['score']) + .5*(np.mean(deltas) if deltas else 0.))
    return float(np.min(margins))


def choose(results, groups):
    best = DEFAULT
    gain = 1e-9
    for policy in POLICIES[1:]:
        value = qualify(results, policy, groups)
        if value is not None and value > gain:
            best, gain = policy, value
    return best


def read_scores(n, paths, mod, assignments, panel_groups):
    out = np.full((n, 2), np.nan, np.float32)
    for folds, wanted in assignments:
        with np.load(paths[mod, tuple(folds)]) as d:
            ids = d['ids']
            use = np.isin(panel_groups[ids], list(wanted))
            target = ids[use]
            if np.isfinite(out[target]).any():
                raise ValueError('Overlapping folds in review scores')
            out[target] = d['logits'][use]
    return out


def evaluate(data, paths, work, device):
    groups = [set(f) for f in FOLDS]
    all_groups = sorted(set.union(*groups))
    panels = data['panels']
    panel_groups = np.array([p['group'] for p in panels])
    n = len(panels)
    features = np.load(work/'features/vectors.npy', mmap_mode='r')
    report = {}
    deploy = {}
    test_logits = {}
    oof_arrays = {}
    for mod, table_names in [('EO', ['EO_pred']), ('IR', ['IR_annot', 'IR_pred'])]:
        tables = [Table(data, name) for name in table_names]
        test_table = Table(data, mod+'_test')
        memory = build_memory([*tables, test_table], work, device)
        neighbors = {}
        thin = {}
        for tab in [*tables, test_table]:
            full = image_votes(tab, features, work, device)
            sparse = image_votes(tab, features, work, device, buckets=4)
            neighbors[tab.name] = dict(neighbors=full, stable_neighbors=supported(full, sparse))
            if tab is not test_table:
                smaller = image_votes(tab, features, work, device, buckets=8)
                thin[tab.name] = dict(neighbors=sparse, stable_neighbors=supported(sparse, smaller))
        assignments = [(tuple(i for i in range(3) if i != k), groups[k]) for k in range(3)]
        oof = read_scores(n, paths, mod, assignments, panel_groups)
        outer_gains = {}
        for k in range(3):
            other_groups = set(all_groups) - groups[k]
            amount = learn_gain(tables, neighbors, other_groups)
            outer_gains.update({g: amount for g in groups[k]})
        results = measurements(tables, oof, all_groups, memory, neighbors, outer_gains)
        outer = {}
        for k in range(3):
            a, b = [i for i in range(3) if i != k]
            tuning = sorted(groups[a] | groups[b])
            # Inner scores exclude the outer fold from BOTH head fitting and threshold choice.
            scores = read_scores(n, paths, mod, [((a,), groups[b]), ((b,), groups[a])], panel_groups)
            inner_gains = {}
            for fit, held in [(a, b), (b, a)]:
                amount = learn_gain(tables, neighbors, groups[fit])
                inner_gains.update({g: amount for g in groups[held]})
            by_policy = measurements(tables, scores, tuning, memory, neighbors, inner_gains)
            outer[k] = choose(by_policy, tuning)
        selected = choose(results, all_groups)
        compact = {}
        for name, by_policy in results.items():
            aggregate = {p: {v: summarize(counts) for v, counts in views.items()}
                         for p, views in by_policy.items()}
            nested = {v: {g: by_policy[outer[k]][v][g] for k in range(3) for g in groups[k]} for v in VIEWS}
            by_policy['nested'] = nested
            aggregate['nested'] = {v: summarize(c) for v, c in nested.items()}
            compact[name] = aggregate
        nested_gain = qualify(results, 'nested', all_groups)
        # An eligible all-flight challenger is exposed separately if inner selection
        # cannot reproduce any gain on genuinely held-out groups.
        confirmed = selected if nested_gain is not None and nested_gain > 1e-9 else DEFAULT
        # After selection, thin the reference photographs again. Keep all choices
        # and fold-fitted gains locked. Baseline geometry/logits remain archived.
        thin_report = {}
        for table in tables:
            source = evidence_source(confirmed)
            if source in ('neighbors','stable_neighbors'):
                values = thin[table.name][source]
            elif source == 'learned_neighbors':
                values = calibrated(table, thin, outer_gains)
            elif source == 'camera':
                values = camera_evidence(table, oof, memory[table.name], all_groups)
            else:
                values = oof[table.ids]
            thin_report[table.name] = {
                view: summarize(table.measure(v, confirmed, all_groups)) for view,v in score_views(values).items()
            }
        final_gain = learn_gain(tables, neighbors, all_groups)
        report[mod] = dict(thinned_reference=thin_report, full_gallery_gain=final_gain, oof_gallery_gains=outer_gains, fit_groups=[sorted(f) for f in FOLDS], outer_policies=outer,
                           full_selection=selected, nested_min_gain=nested_gain,
                           deployed=confirmed, tables=compact)
        deploy[mod] = confirmed
        full_logits = read_scores(n, paths, mod, [((0,1,2), {'test'})], panel_groups)
        test_logits[mod] = dict(head=full_logits[test_table.ids],
                                camera=camera_evidence(test_table, full_logits, memory[test_table.name], ['test']),
                                **neighbors[test_table.name],
                                learned_neighbors=calibrated(test_table, neighbors, {'test': final_gain}))
        for tag, values in [('oof',oof),('test',full_logits)]:
            ids = np.flatnonzero(np.isfinite(values[:,0]))
            oof_arrays[mod+'_'+tag+'_ids'] = ids
            oof_arrays[mod+'_'+tag+'_logits'] = values[ids]
        for tab, info in compact.items():
            base = info[DEFAULT]['paired']['all']
            for method in (*POLICIES, 'nested'):
                v = info[method]['paired']['all']
                print(tab, method, 'TP', v['tp'], 'FP', v['fp'], 'score', round(v['score'],5), flush=True)
            expected = {'EO_pred': (352,156,7), 'IR_annot': (444,423,111)}.get(tab)
            if expected is not None and (base['gt'],base['tp'],base['fp']) != expected:
                raise ValueError(f'Archived V13 replay failed for {tab}: {base}')
    return report, deploy, test_logits, oof_arrays


def export(data, logits, policies, output):
    with gzip.open(ASSETS/'v13.json.gz','rt',encoding='utf-8') as stream:
        base = json.load(stream)
    old = {}
    selected = {}
    keyed = {}
    changed = {}
    for mod in CLASSES:
        table = Table(data, mod+'_test')
        def keys(indices):
            return {(table.frames[i], table.rows[i]['k']) for i in indices}
        keyed[mod] = {(f,r['k']):r for f,r in zip(table.frames,table.rows)}
        old[mod] = keys(table.pick('test', None, DEFAULT))
        expected = {(f,k) for f in data['corr'] for k,item in enumerate(base[f'test/{mod}/image/{f}.jpg'])
                    if item['label'] == CLASSES[mod]}
        if old[mod] != expected:
            raise ValueError(f'{mod}: test replay differs from V13')
        source = evidence_source(policies[mod])
        selected[mod] = keys(table.pick('test', logits[mod][source].mean(1), policies[mod]))
        changed[mod] = dict(before=len(expected), after=len(selected[mod]),
                            added=len(selected[mod]-expected), removed=len(expected-selected[mod]))
    linked_eo = {(f, data['corr'][f][k]) for f,k in selected['IR'] if data['corr'][f][k] >= 0}
    for mod in CLASSES:
        for f,k in old[mod] ^ selected[mod]:
            key = f'test/{mod}/image/{f}.jpg'
            row = keyed[mod][f,k]
            orig = base[key][k]
            if orig['points'] != row['poly']:
                raise ValueError(f'Mismatched proposal {key}/{k}')
            if (f,k) in selected[mod]:
                mate = (f,k) in linked_eo if mod=='EO' else (f,data['corr'][f][k]) in selected['EO']
                orig.update(label=CLASSES[mod], reason=row['paired_reason'] if mate else row['reason'])
            else:
                orig['label'] = 'solar_panel'
                orig.pop('reason', None)
    if len(base) != 1392:
        raise ValueError('Incomplete test set')
    with tempfile.NamedTemporaryFile('w', encoding='utf-8',dir=output.parent,delete=False) as stream:
        tmp = Path(stream.name)
        json.dump(base,stream,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    try:
        subprocess.run([sys.executable, str(ASSETS/'make_submission.py'), '--check', str(tmp),
                        '--test-images', str(ASSETS/'test_images.csv')], check=True)
        tmp.replace(output)
    finally:
        tmp.unlink(missing_ok=True)
    return changed
