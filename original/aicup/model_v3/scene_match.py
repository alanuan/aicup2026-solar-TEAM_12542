"""Nearest training frame (EO thumbnail correlation) for each frame of a split.

Used only to choose the reason family: when a test frame is clearly the same site as a training
group (similarity > SIM_THR), that group's reason family is used; otherwise a universal sentence.

    python scene_match.py --split test --out output/scene_match_test.json
"""
import argparse
import json

import numpy as np
from PIL import Image

import common

SIM_THR = 0.8


def thumb(path):
    a = np.asarray(Image.open(path).convert("L").resize((96, 54)), dtype=np.float32)
    a = a - a.mean()
    return a.ravel() / (np.linalg.norm(a) + 1e-6)


def match(split, frames, exclude=()):
    grp = common.groups()
    train = [f for f in common.train_frames() if grp[f] not in set(exclude)]
    T = np.stack([thumb(common.image_path("train", "EO", f)) for f in train])
    out = {}
    for fr in frames:
        e = thumb(common.image_path(split, "EO", fr))
        s = T @ e
        j = int(s.argmax())
        out[fr] = {"group": grp[train[j]], "sim": float(s[j]), "frame": train[j]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--groups", default="")
    ap.add_argument("--exclude", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.split == "test":
        frames = common.test_frames()
    else:
        grp = common.groups(); sel = set(a.groups.split(","))
        frames = [f for f in common.train_frames() if grp[f] in sel]
    res = match(a.split, frames, [x for x in a.exclude.split(",") if x])
    json.dump(res, open(a.out, "w"), indent=0)
    n = sum(v["sim"] > SIM_THR for v in res.values())
    print("frames", len(res), "matched to a training site:", n)


if __name__ == "__main__":
    main()
