"""Dataset discovery, shared per-image extraction and a temporary training cache."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
import vision as v

MODS = ("EO", "IR")
ANOMALY = {"EO": "crack", "IR": "hotspot"}
FOLDS = ({"G01", "G03", "G08"}, {"G04", "G09", "G10"},
         {"G02", "G05", "G06", "G07", "G11", "G12"})


def read_groups(root):
    with (root / "SolarDefectDataset_supplement/train_groups.csv").open(encoding="utf-8-sig") as f:
        records = list(csv.DictReader(f))
    groups = {r["frame_id"]: r["group"] for r in records}
    if len(records) != len(groups):
        raise ValueError("Repeated frame_id in train_groups.csv")
    for mod in MODS:
        folder = root / "9_16_train_set/train" / mod
        for kind, ext in (("image", "jpg"), ("label", "json")):
            if set(groups) != {p.stem for p in (folder/kind).glob("*."+ext)}:
                raise ValueError(f"{mod}/{kind} and train_groups.csv disagree")
    return groups


def test_list(root):
    with (root / "author-kit_1012/test_images.csv").open(encoding="utf-8-sig") as f:
        keys = [r["filename"] for r in csv.DictReader(f)]
    pairs = sorted({Path(k).stem for k in keys})
    expected = {f"test/{mod}/image/{frame}.jpg" for frame in pairs for mod in MODS}
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("The official list must contain one EO and one IR image per scene")
    return keys, pairs


def images(folder, frame):
    loaded = []
    for mod in MODS:
        with Image.open(folder/mod/"image"/(frame+".jpg")) as im:
            loaded.append(im.convert("RGB"))
    return loaded


def visual(im, polys):
    if not polys:
        return v.appearance(im, [])
    return np.vstack([v.appearance(im, polys[k:k+64]) for k in range(0, len(polys), 64)])


def describe(im, mod):
    polys, meta = v.proposals(im, mod)
    app = visual(im, polys)
    geom = v.geometry_features(polys, meta, im.size)
    return polys, app, geom


def training_scene(task):
    folder, frame, cache = task
    ims = images(folder, frame)
    context = np.concatenate([v.scene(im) for im in ims])
    for im, mod in zip(ims, MODS):
        ann = json.loads((folder/mod/"label"/(frame+".json")).read_text(encoding="utf-8"))
        if im.size != (ann["imageWidth"], ann["imageHeight"]):
            raise ValueError(f"{frame} {mod} dimensions disagree")
        shapes = ann["shapes"]
        if any(s["label"] not in {"solar_panel", ANOMALY[mod]} for s in shapes):
            raise ValueError(f"{frame} {mod} unexpected label")
        gt = [np.asarray(s["points"], np.float32) for s in shapes]
        label = np.array([s["label"] == ANOMALY[mod] for s in shapes], dtype=bool)
        reasons = np.array([s.get("reason") or "" for s in shapes], dtype=str)
        polys, app, geom = describe(im, mod)
        _, iou = v.overlap(gt, polys)
        coords = np.zeros((len(polys), 6, 2), np.float32)
        for i, p in enumerate(polys):
            coords[i, :len(p)] = p
        strong = np.unique(iou.argmax(axis=1)) if len(gt) and len(polys) else np.array([], int)
        strong = strong[iou[:, strong].max(axis=0) >= .65] if len(strong) else strong
        sal = np.zeros((len(polys), 20), np.float32)
        sal[strong] = v.saliency(im, [polys[i] for i in strong])
        gtarea = v.areas(gt)/(im.width*im.height)
        np.savez(cache/f"{frame}_{mod}.npz", app=app, geom=geom, gtapp=visual(im, gt),
                 label=label, reasons=reasons, context=context, iou=iou,
                 gtsal=v.saliency(im, gt), matched_sal=sal, gtarea=gtarea,
                 coords=coords, lengths=np.array([len(p) for p in polys]))
    return frame


def parallel(func, tasks, workers):
    if workers == 1:
        yield from map(func, tasks)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            yield from pool.map(func, tasks, chunksize=1 if len(tasks) <= workers else 2)


def prepare(root, frames, cache, workers):
    cache.mkdir(parents=True, exist_ok=True)
    tasks = [(root/"9_16_train_set/train", f, cache) for f in frames]
    for k, _ in enumerate(parallel(training_scene, tasks, workers), 1):
        if k%100 == 0:
            print(f"Extracted {k}/{len(tasks)} training pairs", flush=True)
