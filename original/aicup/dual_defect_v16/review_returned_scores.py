"""Evaluate a fixed Base/Large consensus correction to the released V16."""
import hashlib
import io
import json
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from encoder import HERE, manifest, write_json
from evaluate_v16 import Table, calibrated, evidence_source, export, score_views, summarize, supported
from visual_neighbors import gallery

WORK = HERE / 'work_resnet18'


def align(scores, table, test):
    prefix = table.mod + ('_test' if test else '_oof')
    ids = scores[prefix+'_ids']
    indices = np.searchsorted(ids, table.ids)
    assert np.all(np.diff(ids) > 0) and np.array_equal(ids[indices], table.ids)
    return scores[prefix+'_logits'][indices]


def consensus(table, models, buckets):
    """Map each head to the other photos' normal and defect reference ranges."""
    result = np.zeros((len(table.ids), 2), np.float32)
    for group_ids in table.by_group.values():
        ids = np.asarray(group_ids)
        bucket = np.array([int.from_bytes(hashlib.sha256(('appearance/'+table.frames[i]).encode()
                                                       ).digest()[:2], 'big') % buckets for i in ids])
        for fold in range(buckets):
            src = ids[bucket == (fold+1) % buckets]
            dst = ids[bucket == fold]
            pos, neg = gallery(table, src, True), gallery(table, src, False)
            if not pos or not neg or not len(dst):
                continue
            deviations = []
            for values in models:
                low = np.quantile(values[neg], .75, axis=0)
                high = np.quantile(values[pos], .25, axis=0)
                # Abstain wherever the reference distributions overlap. A single
                # encoder can contribute at most one unit of review evidence.
                width = high - low
                scaled = (values[dst] - (low+high)/2) / np.maximum(width/2, .25)
                deviations.append(np.where(width > 0, np.clip(scaled,-1.,1.), 0.))
            result[dst] = supported(*deviations)
    return result


def prior(table, buckets, config):
    version = hashlib.sha256((HERE/'visual_neighbors.py').read_bytes()).hexdigest()[:10]
    def cached(b):
        with np.load(WORK/f'neighbors_{version}_{table.name}_{b}.npz') as d:
            assert np.array_equal(d['ids'],table.ids)
            return d['votes']
    dense = cached(buckets)
    if config['deployed'] == 'neighbors':
        return dense
    assert config['deployed'] == 'learned_neighbors'
    values = dict(neighbors=dense, stable_neighbors=supported(dense, cached(buckets*2)))
    gains = {'test':config['full_gallery_gain']} if table.name.endswith('_test') else config['oof_gallery_gains']
    return calibrated(table, {table.name:values}, gains)


def acceptable(base, trial):
    a,b = base['all'],trial['all']
    losses = [b['tp'] < a['tp'], b['fp'] > a['fp'], b['score'] + 1e-9 < a['score']]
    background = 0
    for group, ref in base['groups'].items():
        now = trial['groups'][group]
        if ref['gt']:
            losses.append(now['score'] < ref['score']-.03)
        else:
            background += now['fp']-ref['fp']
    return not any(losses) and background <= 0


def main():
    data = manifest()
    local = json.loads((HERE/'reference/resnet18_report.json').read_text())
    zip_path = HERE.parent/'v16_dinov2_results.zip'
    with ZipFile(zip_path) as archive:
        banks = []
        for name in ('dinov2_base','dinov2_large'):
            with np.load(io.BytesIO(archive.read(name+'/panel_scores.npz'))) as d:
                banks.append({k:d[k] for k in d.files})
    out = {}; promotion = {'EO':True, 'IR':True}; gain = {'EO':False, 'IR':False}
    for name in ('EO_pred','IR_annot','IR_pred'):
        t = Table(data,name); cfg = local['results'][t.mod]; policy = cfg['deployed']
        groups = sorted(t.gt_by_group)
        models = [align(bank,t,False) for bank in banks]
        out[name] = {}
        for b in (2,4):
            base = prior(t,b,cfg)
            correction = consensus(t,models,b)
            strength_limit = 7 if policy=='learned_neighbors' else 4
            trial = np.clip(base,-strength_limit,strength_limit) + correction
            paired = {}
            for label, scores in [('V16',base),('consensus',trial)]:
                paired[label] = {view:summarize(t.measure(v,policy,groups)) for view,v in score_views(scores).items()}
            for view in paired['V16']:
                before = paired['V16'][view]
                saved = (cfg['tables'][name][policy] if b==2 else cfg['thinned_reference'][name])[view]['all']
                assert before['all']['tp']==saved['tp'] and before['all']['fp']==saved['fp'] and np.isclose(before['all']['score'],saved['score'])
                after = paired['consensus'][view]
                promotion[t.mod] &= acceptable(before,after)
                if b==2 and view=='paired':
                    gain[t.mod] |= after['all']['tp'] > before['all']['tp'] and after['all']['score'] > before['all']['score']
            out[name][str(b)] = paired
            print(name,b,[(k,v['paired']['all']) for k,v in paired.items()])
    selected = {mod: bool(v and gain[mod]) for mod,v in promotion.items()}
    report = dict(use_consensus=selected,validation=out)
    if any(selected.values()):
        evidence = {}; policies = {}
        for mod in selected:
            t = Table(data,mod+'_test'); cfg=local['results'][mod]; policy=cfg['deployed']
            p = prior(t,2,cfg)
            if selected[mod]:
                limit = 7 if policy=='learned_neighbors' else 4
                delta = consensus(t,[align(v,t,True) for v in banks],2)
                report.setdefault('test_corrections',{})[mod] = {
                    'candidates':len(p), 'nonzero':int(np.count_nonzero(delta.mean(axis=1))),
                    'positive':int(np.count_nonzero(delta.mean(axis=1)>0)),
                    'negative':int(np.count_nonzero(delta.mean(axis=1)<0))}
                p = np.clip(p,-limit,limit) + delta
            evidence[mod] = {evidence_source(policy):p}
            policies[mod] = policy
        candidate = HERE/'submission_v16_consensus_candidate.json'
        released = (WORK/local['recommended']).read_bytes()
        with tempfile.TemporaryDirectory(dir=HERE) as folder:
            trial = Path(folder)/'candidate.json'
            report['changes_vs_v13'] = export(data,evidence,policies,trial)
            content = trial.read_bytes()
            report['test_sha256'] = hashlib.sha256(content).hexdigest()
            report['identical_to_released_v16'] = content == released
            if content != released:
                trial.replace(candidate)
    write_json(HERE/'returned_scores_review.json',report)
    print(selected)


if __name__=='__main__':
    main()
