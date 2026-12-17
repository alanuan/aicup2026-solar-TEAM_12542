"""Train, validate or predict on the released AI CUP photovoltaic dataset."""
import argparse
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import data
import vision
from model import PanelModel


def write_json(path, obj, compact=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        json.dump(obj, tmp, ensure_ascii=False, allow_nan=False,
                  indent=None if compact else 2, separators=(",", ":") if compact else None)
    os.replace(tmp.name, path)


def fit_one(task):
    cache, frames, mod, destination = task
    start = time.perf_counter()
    fitted = PanelModel.train(cache, frames, mod)
    fitted.save(destination/f"{mod}.npz")
    return mod, round(time.perf_counter()-start, 2)


def fit_components(cache, frames, destination, workers):
    destination.mkdir(parents=True, exist_ok=True)
    tasks = [(cache, frames, mod, destination) for mod in data.MODS]
    for mod, duration in data.parallel(fit_one, tasks, min(2, workers)):
        print(f"Fitted {mod} in {duration}s", flush=True)
    ratios = []
    for frame in frames:
        areas = []
        for mod in data.MODS:
            with np.load(cache/f"{frame}_{mod}.npz") as d:
                sizes = d["gtarea"]
                areas.append(np.percentile(sizes, 60) if len(sizes) else 0)
        if min(areas) > 0:
            ratios.append(np.log(areas[0]/areas[1]))
    write_json(destination/"scene_scale.json", {"eo_ir_log_area_ratio": float(np.median(ratios))})


def train(cache, frames, destination, workers):
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as temp:
        stage = Path(temp)
        fit_components(cache, frames, stage, workers)
        with zipfile.ZipFile(stage/"model.zip", "w") as z:
            for name in ("EO.npz", "IR.npz", "scene_scale.json"):
                z.write(stage/name, name)
        os.replace(stage/"model.zip", destination/"model.zip")


def load_models(path):
    with zipfile.ZipFile(path) as z:
        models = {m: PanelModel.load(io.BytesIO(z.read(f"{m}.npz"))) for m in data.MODS}
        ratio = json.loads(z.read("scene_scale.json"))["eo_ir_log_area_ratio"]
    return models, ratio


def predict_pair(bundle, ims, descriptions, context):
    models, ratio = bundle
    votes = [models[m].panel_scores(app, geom)
             for m, (_, app, geom) in zip(data.MODS, descriptions)]
    ir_scale = PanelModel.typical_area(descriptions[1][2], votes[1])
    eo_scale = ir_scale+ratio if ir_scale is not None else PanelModel.typical_area(descriptions[0][2], votes[0])
    return [models[m].predict(*desc, context, im, scale, score)
            for m, desc, im, scale, score in zip(data.MODS, descriptions, ims, (eo_scale, ir_scale), votes)]


def validate(root, cache, frames, destination, groups):
    bundle = load_models(destination/"model.zip")
    counts = {label: Counter() for label in ("solar_panel", "crack", "hotspot")}
    for frame in frames:
        descriptions, truths = [], []
        for mod in data.MODS:
            with np.load(cache/f"{frame}_{mod}.npz", allow_pickle=False) as d:
                polys = [p[:n] for p, n in zip(d["coords"], d["lengths"])]
                descriptions.append((polys, d["app"], d["geom"]))
                truths.append((d["iou"], d["label"]))
                context = d["context"]
        ims = data.images(root/"9_16_train_set/train", frame)
        predictions = predict_pair(bundle, ims, descriptions, context)
        for mod, (output, keep), (ious, label) in zip(data.MODS, predictions, truths):
            iou = ious[:, keep]
            for cls in ("solar_panel", data.ANOMALY[mod]):
                objects = np.flatnonzero(label == (cls != "solar_panel"))
                preds = [i for i, obj in enumerate(output) if obj["label"] == cls]
                scores = iou[np.ix_(objects, preds)]
                gi, pi = np.nonzero(scores >= .50)
                used_g, used_p = set(), set()
                for k in np.argsort(-scores[gi, pi], kind="stable"):
                    g, p = int(gi[k]), int(pi[k])
                    if g not in used_g and p not in used_p:
                        used_g.add(g)
                        used_p.add(p)
                cnt = counts[cls]
                cnt.update(gt=len(objects), pred=len(preds), tp=len(used_g))
    return dict(held_out_groups=sorted({groups[f] for f in frames}),
                validation_pairs=len(frames), training_pairs=len(groups)-len(frames),
                per_class=summarize(counts))


def summarize(counts):
    for cnt in counts.values():
        cnt.update(precision=cnt["tp"]/max(1, cnt["pred"]), recall=cnt["tp"]/max(1, cnt["gt"]),
                   f1=2*cnt["tp"]/max(1, cnt["gt"]+cnt["pred"]))
    return counts


_WORKER_MODELS = {}


def predict_scene(task):
    folder, frame, destination = task
    if destination not in _WORKER_MODELS:
        _WORKER_MODELS[destination] = load_models(destination)
    models = _WORKER_MODELS[destination]
    ims = data.images(folder, frame)
    context = np.concatenate([vision.scene(im) for im in ims])
    descriptions = [data.describe(im, mod) for im, mod in zip(ims, data.MODS)]
    outputs = predict_pair(models, ims, descriptions, context)
    return {f"test/{mod}/image/{frame}.jpg": pred for mod, (pred, _) in zip(data.MODS, outputs)}


def predict(root, out, workers, weights):
    keys, frames = data.test_list(root)
    tasks = [(root/"9_30_test_set/test", f, weights) for f in frames]
    answers = {}
    for k, pair in enumerate(data.parallel(predict_scene, tasks, workers), 1):
        answers.update(pair)
        if k % 100 == 0:
            print(f"Predicted {k}/{len(frames)} test pairs", flush=True)
    if set(answers) != set(keys):
        raise ValueError("Predicted keys differ from author kit")
    submission = out/"submission.json"
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as staging:
        pending = Path(staging)/"submission.json"
        write_json(pending, {k: answers[k] for k in keys}, compact=True)
        subprocess.run([sys.executable, str(root/"author-kit_1012/make_submission.py"),
                        "--check", str(pending)], check=True)
        os.replace(pending, submission)
    return dict(test_pairs=len(frames), images=len(keys), bytes=submission.stat().st_size,
                detections=Counter(obj["label"] for objects in answers.values() for obj in objects))


def run(args, cache):
    root, out = args.root.resolve(), args.output.resolve()
    start = time.perf_counter()
    previous = start
    times = {}
    def mark(key):
        nonlocal previous
        now = time.perf_counter()
        times[key] = round(now-previous, 2)
        previous = now
        print(f"{key}: {times[key]}s", flush=True)

    report = {"workers": args.workers}
    if args.command in ("all", "train", "validate"):
        groups = data.read_groups(root)
        frames = sorted(groups)
        data.prepare(root, frames, cache, args.workers)
        mark("training_feature_extraction_seconds")
        if args.command in ("all", "validate"):
            covered = [g for fold in data.FOLDS for g in fold]
            if set(covered) != set(groups.values()) or len(covered) != len(set(covered)):
                raise ValueError("Validation folds must partition all training groups")
            folds = []
            for split in data.FOLDS:
                holdout = [f for f in frames if groups[f] in split]
                fit = [f for f in frames if groups[f] not in split]
                with tempfile.TemporaryDirectory() as temp:
                    train(cache, fit, Path(temp), args.workers)
                    folds.append(validate(root, cache, holdout, Path(temp), groups))
            pooled = {cls: Counter({k: sum(f["per_class"][cls][k] for f in folds)
                                    for k in ("gt","pred","tp")})
                      for cls in ("solar_panel","crack","hotspot")}
            pooled = summarize(pooled)
            report["validation"] = dict(metric="Class-aware greedy polygon F1 at IoU >= 0.50",
                                        folds=folds, per_class=pooled,
                                        macro_f1=float(np.mean([c["f1"] for c in pooled.values()])))
            mark("group_cross_validation_seconds")
            write_json(out/"validation.json", report["validation"])
        if args.command in ("all", "train"):
            train(cache, frames, out, args.workers)
            mark("full_fit_seconds")
            report["full_training_pairs"] = len(frames)
    if args.command in ("all", "predict"):
        weights = args.model.resolve() if args.model else out/"model.zip"
        report["prediction"] = predict(root, out, args.workers, weights)
        mark("test_prediction_and_format_check_seconds")
    report["timing"] = times
    report["elapsed_seconds"] = round(time.perf_counter()-start, 2)
    write_json(out/(args.command+"_run.json"), report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["all", "train", "validate", "predict"])
    parser.add_argument("--root", type=Path, default=vision.HERE.parent)
    parser.add_argument("--output", type=Path, default=vision.HERE/"output")
    parser.add_argument("--model", type=Path, help="model.zip to use with predict")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.model and args.command != "predict":
        parser.error("--model applies to predict only")
    vision.build()
    with tempfile.TemporaryDirectory(prefix="solar-features-") as temp:
        run(args, Path(temp))


if __name__ == "__main__":
    main()
