"""Run frozen Base and Large encoders in sequence on one GPU and export one final entry."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np

from compare_backbones import REFERENCE, evidence_arrays, improves
from encoder import HERE, digest, manifest, write_json
from evaluate_v16 import evidence_source, export


def combine_runs(work, variants):
    local = json.loads((REFERENCE/'resnet18_report.json').read_text())
    results = {'resnet18': local}
    files = {'resnet18': REFERENCE/'resnet18_evidence.npz'}
    for variant in variants:
        results[variant] = json.loads((work/variant/'report.json').read_text())
        files[variant] = work/variant/'selected_evidence.npz'
        if results[variant]['protocol'] != local['protocol']:
            raise RuntimeError('Compared runs use different evaluation protocols')
    data = manifest()
    picks = {}
    policies = {}
    evidence = {}
    for mod in ('EO', 'IR'):
        winner = 'resnet18'
        for variant in variants:
            report = results[variant]
            proposed = report['submissions'][report['recommended']]
            if proposed['sources'][mod] == 'dinov2' and improves(report['results'][mod],results[winner]['results'][mod]):
                winner = variant
        picks[mod] = winner
        rule = results[winner]['results'][mod]['deployed']
        with np.load(files[winner]) as selected:
            ids = np.array([r['image'] for r in data['tables'][mod+'_test']])
            array = selected[mod+'_evidence']
            if not np.array_equal(ids, selected[mod+'_ids']) or array.shape != (len(ids),2) or not np.isfinite(array).all():
                raise ValueError('Misaligned final scores')
            evidence[mod] = {evidence_source(rule): array}
        policies[mod] = rule
    retain = set(picks.values()) == {'resnet18'}
    filename = 'retained_v16_resnet18.json' if retain else 'submission_v16_server.json'
    changes = export(data, evidence, policies, work/filename)
    entry_hash = digest(work/filename)
    if retain and entry_hash != local['submissions'][local['recommended']]['sha256']:
        raise ValueError('Retained submission differs from verified local V16')
    report = dict(recommended=filename, sha256=entry_hash, compared=['resnet18', *variants],
                  selected_backbones=picks, selected_policies=policies, changes_vs_v13=changes,
                  metrics={m:results[p]['results'][m] for m,p in picks.items()})
    write_json(work/'report.json', report)
    temp = work/'final_evidence.tmp.npz'
    np.savez_compressed(temp, **evidence_arrays(data, evidence, policies))
    temp.replace(work/'final_evidence.npz')
    destination = work/'v16_dinov2_results.zip'
    temp = destination.with_suffix('.tmp')
    with zipfile.ZipFile(temp, 'w', zipfile.ZIP_DEFLATED) as archive:
        for item in (filename,'report.json','final_evidence.npz'):
            archive.write(work/item, item)
        for variant in variants:
            for item in ('report.json','panel_scores.npz','selected_evidence.npz','fit_settings.json',
                         'EO_012_head.pt','IR_012_head.pt'):
                archive.write(work/variant/item, variant+'/'+item)
    with zipfile.ZipFile(temp) as archive:
        if archive.testzip():
            raise IOError('Damaged result archive')
    temp.replace(destination)
    print('Final', picks, filename, entry_hash, flush=True)
    print('Return', destination, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--work', type=Path, default=HERE/'work_dinov2')
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--base-model', default='facebook/dinov2-base')
    p.add_argument('--large-model', default='facebook/dinov2-large')
    p.add_argument('--base-only', action='store_true')
    cfg = p.parse_args()
    cfg.work.mkdir(parents=True, exist_ok=True)
    variants = ['dinov2_base'] if cfg.base_only else ['dinov2_base', 'dinov2_large']
    with (cfg.work/'.compare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for variant in variants:
            small = variant == 'dinov2_base'
            args = [sys.executable, '-u', str(HERE/'run_v16.py'), '--encoder', 'dinov2',
                    '--device', 'cuda', '--batch', str(cfg.batch if small else min(16,cfg.batch)),
                    '--model-path', cfg.base_model if small else cfg.large_model, '--work', str(cfg.work/variant)]
            print('Running', variant, flush=True)
            subprocess.run(args, check=True)
        combine_runs(cfg.work, variants)


if __name__ == '__main__':
    main()
