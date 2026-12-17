"""Match archived detector-v2 votes to the exact train/test panel polygons used by the ranker."""
import argparse
from collections import defaultdict
import gzip
import json
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'model_v2'))
import ensemble
sys.path.insert(0, str(ROOT / 'model_v3'))
sys.path.insert(0, str(ROOT / 'hotspot_review'))
import review
import numpy as np


def main(cache):
    root = ROOT / 'model_v3'
    regions = pickle.load(open(root / 'output/cache_test.pkl', 'rb'))
    test = {r['frame']: r for r in regions if r['ir_color']}
    selected = defaultdict(list)
    for line in open(root / 'vlm_pack/meta.jsonl'):
        m = json.loads(line)
        if m.get('kind') == 'synthetic' or (m['split'] == 'test' and m['frame'] not in test):
            continue
        selected[m['split'], m['frame'], m['mod']].append(m)
    with gzip.open(ROOT / 'crack_gpu_results/scores.json.gz', 'rt') as handle:
        geo = {f['frame']: f['rows'] for f in json.load(handle)['predicted_fused']['frames']}
    votes = {}
    for split, frame in sorted({(s, f) for s, f, mod in selected}):
        folder, raw = ('oof', 'votes') if split == 'train' else ('test', 'test_votes')
        polys, fields = ensemble.get_scene(cache / folder, cache / raw, frame)
        scores, _ = ensemble.combine(polys, fields)
        for i, mod in enumerate(('EO', 'IR')):
            if split == 'train':
                path = ROOT / '9_16_train_set' / 'train' / mod / 'label' / (frame + '.json')
                target = [shape['points'] for shape in json.load(open(path))['shapes']]
            else:
                target = test[frame][mod]['polys']
            expert = list(zip(polys[i], scores[i], fields[i]['unreliable']))
            aligned = review.align(target, expert)
            if split == 'train' and mod == 'EO':
                proposals = geo[frame]
                extra = review.align([r['poly'] for r in proposals], expert)
                for r, value in zip(proposals, extra):
                    votes[f"proposal_{frame}_{r['k']}"] = float(value) if np.isfinite(value) else None
            for m in selected[split, frame, mod]:
                s = aligned[m['k']]
                votes[m['id']] = float(s) if np.isfinite(s) else None
    with gzip.open(HERE / 'aligned_votes.json.gz', 'wt') as handle:
        json.dump(votes, handle, allow_nan=False, separators=(',', ':'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path)
    main(parser.parse_args().cache)
