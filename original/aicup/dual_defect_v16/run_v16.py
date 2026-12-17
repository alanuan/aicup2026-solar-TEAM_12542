"""Train, validate by held-out flights, and build a checked challenge submission."""
import fcntl
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import torch

from compare_backbones import compare_local, evidence_arrays, protocol
from encoder import ASSETS, HERE, digest, encode, manifest, parser, setup, write_json
from evaluate_v16 import DEFAULT, evaluate, export
from fit import FOLDS, STEPS, fit_all


def run(cfg, work):
    data = manifest()
    start = time.monotonic()
    settings = encode(cfg, data, work)
    settings = dict(settings, head_code=digest(HERE/'fit.py'), steps=STEPS, folds=[list(x) for x in FOLDS],
                    head_device=str(cfg.device))
    config = work/'fit_settings.json'
    if config.exists() and json.loads(config.read_text()) != settings:
        raise ValueError('Incompatible fitted heads. Use another --work directory.')
    write_json(config, settings)
    paths = fit_all(data, work, torch.device(cfg.device))
    report, policies, scores, arrays = evaluate(data, paths, work, torch.device(cfg.device))
    sources = {mod: cfg.encoder for mod in policies}
    local_hash = None
    if cfg.encoder == 'dinov2':
        policies, sources, local_hash = compare_local(data, report, policies, scores, settings)
    if all(p == DEFAULT for p in policies.values()):
        name = 'retained_v13.json'
    elif cfg.encoder == 'dinov2' and all(s == 'resnet18' for s in sources.values()):
        name = 'retained_v16_resnet18.json'
    elif len(set(sources.values())) > 1:
        name = 'submission_v16_mixed.json'
    else:
        name = f'submission_v16_{cfg.encoder}.json'
    changes = export(data, scores, policies, work/name)
    entry_hash = digest(work/name)
    if name == 'retained_v16_resnet18.json' and entry_hash != local_hash:
        raise ValueError('Local submission replay differs from the archived official-format file')
    submissions = {name: dict(policy=policies, changes=changes, sha256=entry_hash, sources=sources)}
    evidence_tmp = work/'selected_evidence.tmp.npz'
    np.savez_compressed(evidence_tmp, **evidence_arrays(data, scores, policies))
    evidence_tmp.replace(work/'selected_evidence.npz')
    detail = dict(results=report, submissions=submissions, recommended=name, backbone=settings, protocol=protocol(),
                  validation_reference=dict(EO_pred='V13 on predicted EO polygons',
                      IR_annot='V13 classifier on annotated IR polygons; classification F1',
                      IR_pred='Independent V2 detector on predicted IR polygons; hotspot TIoU'),
                  baseline_sha256_compressed=digest(ASSETS/'v13.json.gz'),
                  elapsed_this_invocation_s=round(time.monotonic()-start,1),
                  device=torch.cuda.get_device_name() if cfg.device.startswith('cuda') else cfg.device)
    write_json(work/'report.json', detail)
    tmp = work/'panel_scores.tmp.npz'
    np.savez_compressed(tmp, **arrays)
    tmp.replace(work/'panel_scores.npz')
    dest = work / f'v16_{cfg.encoder}_results.zip'
    archive_tmp = dest.with_suffix('.tmp')
    with zipfile.ZipFile(archive_tmp, 'w', zipfile.ZIP_DEFLATED) as archive:
        for file in ('report.json','panel_scores.npz','selected_evidence.npz','fit_settings.json','EO_012_head.pt','IR_012_head.pt',*submissions):
            archive.write(work/file, file)
    with zipfile.ZipFile(archive_tmp) as archive:
        if archive.testzip():
            raise IOError('Corrupt result archive')
    archive_tmp.replace(dest)
    print('Recommendation:', name, policies, changes, flush=True)
    print('Return this archive:', dest, flush=True)


if __name__ == '__main__':
    opts = parser().parse_args()
    folder = setup(opts)
    with (folder/'.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(opts, folder)
