"""Replay the thermal baseline and generate an IR-only revision of the V9 submission."""
import argparse
import gzip
import json
import os
import pickle
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/'model_v3'))
import common
import decide
import track
import review

FOLD_A = {'G02','G05','G06','G07','G11','G12'}


def inputs(split):
    tag = 'foldA' if split == 'train' else 'test'
    folder = Path(common.OUT)
    with (folder/f'cache_{tag}.pkl').open('rb') as handle:
        records = pickle.load(handle)
    with (folder/f'track_{tag}.pkl').open('rb') as handle:
        tr = pickle.load(handle)
    with threadpool_limits(limits=2):
        models = decide.fit_models(FOLD_A if split == 'train' else set())
        models['mode'] = {'IR': 'stack'}
        single = {r['frame']: decide.module_probs(models, 'IR', r['IR']['F'], r['IR']['cnn']) for r in records}
    smoothed = track.smooth(single, tr['links'], tr['neighbours'], 'IR')
    return records, single, smoothed


def validation(expert):
    recs, raw, smooth = inputs('train')
    frames = {r['frame']: r['IR']['polys'] for r in recs}
    gt = {f: [s for s in common.load_shapes('IR', f) if s['label']=='hotspot'] for f in frames}
    baseline, revised, untracked_base, untracked_new = {}, {}, {}, {}
    for f, polys in frames.items():
        second = review.align(polys, expert[f])
        for prob, old, new in [(smooth[f], baseline, revised), (raw[f], untracked_base, untracked_new)]:
            old[f] = review.select(prob, review.MULTIVIEW_THRESHOLD)
            new[f] = review.revise(prob, second, old[f], prob, review.MULTIVIEW_THRESHOLD)
    metrics = {name:review.measure(frames, gt, values) for name, values in [
        ('before',baseline), ('after',revised), ('single_before',untracked_base), ('single_after',untracked_new)]}
    if (metrics['before']['tp'], metrics['before']['fp']) != (169,56):
        raise ValueError('Original IR validation did not reproduce')
    return metrics


def panel_check(expert):
    # Archived held-out CNN/VLM probabilities are available on annotated panel crops.
    sys.path.insert(0, str(ROOT/'model_v3/vlm'))
    import combine
    ours = combine.ours_oof()
    vlm = {**combine.read(str(Path(combine.R)/'foldA_heldout.jsonl')),
           **combine.read(str(Path(combine.R)/'foldB_heldout.jsonl'))}
    entries = defaultdict(dict)
    with open(combine.META) as handle:
        for m in map(json.loads,handle):
            key = ('IR', m['frame'], m['k'])
            if m['split']=='train' and m['mod']=='IR' and m['kind']!='synthetic' and key in ours and m['id'] in vlm:
                entries[m['frame']][m['k']] = vlm[m['id']]
    groups = common.groups()
    totals = defaultdict(lambda: np.zeros((2,3),int))
    for f, rows in entries.items():
        ids = sorted(rows)
        panels = common.load_shapes('IR', f)
        y = np.asarray([panels[i]['label']=='hotspot' for i in ids])
        thermal = np.asarray([ours['IR', f, i] for i in ids])
        signal = np.minimum(thermal, [rows[i] for i in ids])
        m = review.align([panels[i]['points'] for i in ids], expert[f])
        before = review.select(signal, review.VLM_THRESHOLD)
        after = review.revise(thermal, m, before, signal)
        for i, choose in enumerate((before, after)):
            totals[groups[f]][i] += [sum(y & choose), sum(~y & choose), sum(y & ~choose)]
    other = sum(v for g,v in totals.items() if g not in FOLD_A)
    return dict(other_groups_tp_fp_fn=other.tolist(), all_groups={k:v.tolist() for k,v in sorted(totals.items())},
                other_photos=sum(groups[f] not in FOLD_A for f in entries),
                other_panels=sum(len(v) for f,v in entries.items() if groups[f] not in FOLD_A))


def export(expert, base, out):
    records, _, smooth = inputs('test')
    original = json.loads(base.read_bytes())
    result = dict(original)
    sites = json.loads((Path(common.OUT)/'scene_match_test.json').read_bytes())
    vlm_file = ROOT/'model_v3/vlm_results/results/full_test.jsonl'
    with vlm_file.open() as handle:
        vlm = {row['id']:row['p'] for row in map(json.loads,handle)}
    gains = losses = changed_frames = 0
    for r in records:
        if r['ir_color']:
            continue
        f = r['frame']
        key = common.test_key('IR',f)
        current = original[key]
        polys = r['IR']['polys']
        if [s['points'] for s in current] != polys:
            raise ValueError(f'IR geometry changed in {f}')
        was = np.array([s['label']=='hotspot' for s in current], dtype=bool)
        prob = smooth[f]
        signal = np.minimum(prob,[vlm.get(f'test_IR_{f}_{i}',0.) for i in range(len(prob))])
        if not np.array_equal(review.select(signal,review.VLM_THRESHOLD),was):
            raise ValueError(f'Could not reproduce V9 at {f}')
        new = review.revise(prob,review.align(polys,expert[f]),was,signal)
        if np.array_equal(new,was):
            continue
        eo = original[common.test_key('EO', f)]
        items = list(current)
        for i in np.flatnonzero(new!=was):
            if new[i]:
                family = decide.site_family({'site':sites},f,'IR')
                match = r['corr'][i]
                if not family:
                    family = 'hot_breakage' if match>=0 and eo[match]['label']=='crack' else 'hot_microcrack'
                items[i] = dict(points=current[i]['points'], label='hotspot', reason=decide.REASONS[family])
            else:
                items[i] = dict(points=current[i]['points'], label='solar_panel')
        result[key] = items
        gains += int(sum(new & ~was))
        losses += int(sum(~new & was))
        changed_frames += 1
    fd, temp = tempfile.mkstemp(dir=out.parent, suffix='.json')
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as stream:
            json.dump(result,stream,ensure_ascii=False,separators=(',',':'),allow_nan=False)
        subprocess.run([sys.executable,str(ROOT/'author-kit_1012/make_submission.py'),'--check',temp],check=True)
        if out.exists():
            if out.read_bytes()!=Path(temp).read_bytes():
                raise FileExistsError(out)
        else:
            os.link(temp,out)
    finally:
        Path(temp).unlink(missing_ok=True)
    return dict(added=gains,removed=losses,changed_frames=changed_frames)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,default=ROOT.parent/'submission_v9_crack_consensus.json')
    parser.add_argument('--out',type=Path,default=ROOT.parent/'submission_v10_hotspot_review.json')
    args=parser.parse_args()
    with gzip.open(HERE/'expert_scores.json.gz','rt') as handle:
        experts=json.load(handle)
    report=dict(fold_A_detector_pre_vlm=validation(experts['train']),heldout_panel_replay=panel_check(experts['train']))
    report['test_changes']=export(experts['test'],args.base,args.out)
    path=HERE/'validation.json'
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(report,indent=2)+'\n')
    tmp.replace(path)
    print(json.dumps(report,ensure_ascii=False),flush=True)
