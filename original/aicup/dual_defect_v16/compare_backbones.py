"""Compare a server run to the measured local model, one modality at a time."""
import json

import numpy as np

from encoder import HERE, digest
from evaluate_v16 import DEFAULT, VIEWS, evidence_source

REFERENCE = HERE / 'reference'


def evidence_arrays(data, logits, policies):
    payload = {}
    for mod, rule in policies.items():
        payload[mod+'_ids'] = np.array([r['image'] for r in data['tables'][mod+'_test']], dtype=np.int64)
        payload[mod+'_evidence'] = logits[mod][evidence_source(rule)]
    return payload


def improves(current, existing):
    # Compare like-for-like on detection geometry and annotation crops. Require
    # agreement between the selected candidate and the nested selection procedure.
    if current['deployed'] == DEFAULT:
        return False
    gains = []
    for table in existing['tables']:
        for cur, ref in [(current['deployed'], existing['deployed']), ('nested', 'nested')]:
            for view in VIEWS:
                a = current['tables'][table][cur][view]
                b = existing['tables'][table][ref][view]
                candidate, base = a['all'], b['all']
                if candidate['gt'] != base['gt']:
                    raise ValueError('Local and server validation tables disagree')
                if candidate['tp'] < base['tp'] or candidate['fp'] > base['fp'] or candidate['score']+1e-9 < base['score']:
                    return False
                for g, before in b['groups'].items():
                    after = a['groups'][g]
                    if before['gt'] and after['score'] + .03 < before['score']:
                        return False
                gains.append(candidate['score'] - base['score'])
    for table, views in existing['thinned_reference'].items():
        for view, ref in views.items():
            cur = current['thinned_reference'][table][view]['all']
            if cur['score']+1e-9 < ref['all']['score']:
                return False
    return any(x > 1e-7 for x in gains)


def compare_local(data, current, policies, logits, settings):
    local = json.loads((REFERENCE/'resnet18_report.json').read_text())
    for field in ('manifest', 'crops'):
        if settings[field] != local['backbone'][field]:
            raise ValueError('Local reference and current run have different inputs')
    if local['protocol'] != protocol():
        raise ValueError('Local and server scoring code differs. Refresh the reference together with the code.')
    chosen = dict(policies)
    sources = {}
    with np.load(REFERENCE/'resnet18_evidence.npz') as ref:
        for mod in chosen:
            if improves(current[mod], local['results'][mod]):
                sources[mod] = 'dinov2'
                continue
            ids = np.array([r['image'] for r in data['tables'][mod+'_test']])
            evidence = ref[mod+'_evidence']
            if not np.array_equal(ids, ref[mod+'_ids']) or evidence.shape != (len(ids),2) or not np.isfinite(evidence).all():
                raise ValueError('Invalid reference evidence for '+mod)
            chosen[mod] = local['results'][mod]['deployed']
            logits[mod] = {evidence_source(chosen[mod]): evidence}
            sources[mod] = 'resnet18'
    return chosen, sources, local['submissions'][local['recommended']]['sha256']


def protocol():
    return {name: digest(HERE/name) for name in ('evaluate_v16.py','metric.py','fit.py','calibrate.py',
                                                 'encoder.py','normal_reference.py','visual_neighbors.py')}
