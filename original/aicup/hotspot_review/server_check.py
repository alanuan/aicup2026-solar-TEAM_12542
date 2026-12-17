"""Evaluate the fixed V9 and V10 IR policies using held-out detectors and VLMs."""
import argparse
import gc
import gzip
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ASSETS = HERE/'assets'
WORK = HERE/'work'


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    with gzip.open(tmp, 'wt', encoding='utf-8') as stream:
        json.dump(obj, stream, separators=(',', ':'), allow_nan=False)
    tmp.replace(path)


def read(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return json.load(stream)


def prepare_b(old, hold, groups):
    import anomaly
    import common
    import decide
    import defect_cnn
    import seg
    import track
    from threadpoolctl import threadpool_limits

    path = WORK/'foldB.json.gz'
    if path.is_file():
        return read(path)
    cache = WORK/'IR_crops.pkl'
    if not cache.is_file():
        temp = WORK/'IR_crops.building.pkl'
        defect_cnn.CACHE = str(temp)
        defect_cnn.build_cache('IR')
        temp.replace(cache)
    defect_cnn.CACHE = str(cache)
    checkpoint = WORK/'IR_classifier.pt'
    if not checkpoint.is_file():
        training = defect_cnn.load_cache('IR')
        net = defect_cnn.train_model(training, ~np.isin(training['group'],sorted(hold)), 'IR', 2000)
        temp = checkpoint.with_suffix('.tmp')
        torch.save({'holdout':sorted(hold), 'state':net.state_dict()}, temp)
        temp.replace(checkpoint)
        del training, net
    bundle = torch.load(checkpoint, map_location='cpu')
    if set(bundle['holdout']) != hold:
        raise ValueError('Different IR training split in the saved model')
    net = defect_cnn.Net(pretrained=False)
    net.load_state_dict(bundle['state'])
    net = net.cuda().eval()
    segmenter = old.load_seg_train(hold)
    with threadpool_limits(limits=2):
        models = decide.fit_models(hold)
        models['mode'] = {'IR':'stack'}
        items = {}
        for f in sorted(groups):
            if groups[f] not in hold:
                continue
            img = common.load_image('train','IR',f)
            polys = seg.segment([segmenter], img, 'IR')
            prob = np.array([], dtype=float)
            if polys:
                image = np.asarray(img)
                crops, ref = defect_cnn.frame_modules(image, polys, 'IR')
                cnn = defect_cnn.score(net, crops, np.repeat(ref[None], len(crops), axis=0))
                features = anomaly.frame_features(image, polys, 'IR')[0]
                prob = decide.module_probs(models, 'IR', features, cnn)
            items[f] = dict(polys=[np.asarray(p).tolist() for p in polys], raw=prob.tolist())
    # The previous track implementation needs EO and IR entries, only IR is scored here.
    records = [dict(frame=f, EO={'polys':[]}, IR={'polys':r['polys']}) for f,r in items.items()]
    with np.load(ASSETS/'scene_embed.npz', allow_pickle=True) as data:
        tr = track.build(records, 'train', list(data['tr']), data['Etr'])
    smooth = track.smooth({f:np.asarray(r['raw']) for f,r in items.items()},tr['links'],tr['neighbours'],'IR')
    for f,r in items.items():
        r['smooth'] = smooth[f].tolist()
    save(path, items)
    return items


def probabilities(old, fold, held, settings, records):
    import common
    import vlm_lib
    cache = WORK/f'vlm_{fold}.json.gz'
    if cache.exists():
        return read(cache)
    crops = WORK/f'crops_{fold}'
    crops.mkdir(exist_ok=True)
    items, keys = [], []
    for frame, record in records.items():
        prob = np.asarray(record['raw'])
        shortlist = [k for k in np.argsort(-prob)[:6] if prob[k]>=.01]
        if not shortlist:
            continue
        img = common.load_image('train','IR',frame)
        for k in shortlist:
            name = f'{frame}_{k}.jpg'
            old.crop_panel(img,record['polys'][k]).save(crops/name,quality=92)
            items.append(dict(file=name, mod='IR'))
            keys.append(name)
    adapter = old.adapter(fold, held, settings)
    gc.collect()
    torch.cuda.empty_cache()
    model, processor = vlm_lib.load_model(settings.model, lora=str(adapter))
    p = vlm_lib.score(model, processor, items, str(crops), settings.batch)
    if len(p)!=len(keys) or not np.all(np.isfinite(p)):
        raise ValueError('Invalid held-out VLM probabilities')
    values = dict(zip(keys,p))
    save(cache, values)
    return values


def evaluate(records, vlm, expert, truth):
    import review
    before, after, frames = {}, {}, {}
    for f,r in records.items():
        frames[f] = r['polys']
        smooth = np.array(r['smooth'])
        scores = np.minimum(smooth,[vlm.get(f'{f}_{i}.jpg',0.) for i in range(len(smooth))])
        before[f] = review.select(scores, review.VLM_THRESHOLD)
        after[f] = review.revise(smooth,review.align(r['polys'],expert[f]),before[f],scores)
    return {name:review.measure(frames,truth,choices) for name,choices in [('v9',before),('v10',after)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kit', type=Path, default=Path(os.environ.get('CRACK_KIT', str(HERE.parent/'crack_cap_study'))))
    parser.add_argument('--model', default=os.environ.get('MODEL','Qwen/Qwen2.5-VL-7B-Instruct'))
    parser.add_argument('--adapters', type=Path, default=os.environ.get('ADAPTERS') or None)
    parser.add_argument('--batch', type=int, default=4)
    args = parser.parse_args()
    kit = args.kit.resolve()
    if not (kit/'gpu_run.py').is_file() or not (kit/'9_16_train_set/train/IR/image').is_dir():
        raise SystemExit('請把本驗證資料夾與先前解壓的 crack_cap_study 放在同一層，或指定 CRACK_KIT。')
    if not torch.cuda.is_available():
        raise SystemExit('完整驗證需要 NVIDIA CUDA。')
    sys.path[:0] = [str(kit), str(ASSETS)]
    import gpu_run as old
    import common
    import anomaly
    import defect_cnn
    import seg
    os.environ['TORCH_HOME'] = str(kit/'gpu/torch_cache')
    common.TRAIN = str(kit/'9_16_train_set/train')
    common.GROUPS_CSV = str(kit/'SolarDefectDataset_supplement/train_groups.csv')
    common.OUT = str(ASSETS)
    anomaly.DEVICE = defect_cnn.DEVICE = seg.DEVICE = torch.device('cuda')
    old.WORK.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    # Reuse the same held-out LoRA directories that were used for the crack study.
    old_cfg = old.WORK/'settings.json'
    adapters = args.adapters
    if adapters is None and old_cfg.is_file():
        previous = json.loads(old_cfg.read_text()).get('adapters')
        if previous and Path(previous).is_dir():
            adapters = Path(previous)
    settings = SimpleNamespace(model=args.model, adapters=adapters, batch=args.batch, train_batch=4, accum=4)
    config = dict(model=settings.model, kit=str(kit), adapters=str(adapters))
    config_path = WORK/'run_config.json'
    if config_path.exists() and json.loads(config_path.read_text())!=config:
        raise ValueError('使用不同權重時請保留原目錄並在另一份解壓資料夾執行。')
    config_path.write_text(json.dumps(config))
    groups = common.groups()
    truth = {f:[s for s in common.load_shapes('IR',f) if s['label']=='hotspot'] for f in groups}
    experts = read(ASSETS/'expert_train.json.gz')
    all_records, all_vlm, report = {}, {}, {}
    for fold, held in [('A',old.HOLD_A), ('B',set(groups.values())-old.HOLD_A)]:
        records = read(ASSETS/'foldA.json.gz') if fold=='A' else prepare_b(old, held, groups)
        if set(records)!={f for f,g in groups.items() if g in held}:
            raise ValueError(f'Incomplete fold {fold}')
        vlm = probabilities(old,fold,held,settings,records)
        report[fold] = evaluate(records,vlm,experts,truth)
        print(fold,report[fold],flush=True)
        all_records.update(records)
        all_vlm.update(vlm)
    report['all'] = evaluate(all_records,all_vlm,experts,truth)
    report['by_group'] = {g:evaluate({f:r for f,r in all_records.items() if groups[f]==g},all_vlm,experts,truth)
                          for g in sorted(set(groups.values()))}
    path = HERE/'hotspot_gpu_results.json'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(report, indent=2)+'\n')
    tmp.replace(path)
    print('完成',path,report['all'],flush=True)


if __name__ == '__main__':
    main()
