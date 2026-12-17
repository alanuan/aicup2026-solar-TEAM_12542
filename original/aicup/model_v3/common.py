"""Shared paths and data helpers for model_v3."""
import csv
import glob
import json
import os

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TRAIN = os.path.join(ROOT, "9_16_train_set", "train")
TEST = os.path.join(ROOT, "9_30_test_set", "test")
KIT = os.path.join(ROOT, "author-kit_1012")
GROUPS_CSV = os.path.join(ROOT, "SolarDefectDataset_supplement", "train_groups.csv")
OUT = os.path.join(HERE, "output")

# working scale per modality (image is resized by this factor before the segmentation net)
WORK_SCALE = {"EO": 2.0 / 3.0, "IR": 1.5}


def groups():
    with open(GROUPS_CSV, encoding="utf-8") as f:
        return {r["frame_id"]: r["group"] for r in csv.DictReader(f)}


def train_frames():
    return sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(TRAIN, "EO", "image", "*.jpg")))


def test_frames():
    return sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(TEST, "EO", "image", "*.jpg")))


def image_path(split, mod, frame):
    base = TRAIN if split == "train" else TEST
    return os.path.join(base, mod, "image", frame + ".jpg")


def load_image(split, mod, frame):
    return Image.open(image_path(split, mod, frame)).convert("RGB")


def load_shapes(mod, frame):
    with open(os.path.join(TRAIN, mod, "label", frame + ".json"), encoding="utf-8") as f:
        return json.load(f)["shapes"]


def test_key(mod, frame):
    return "test/{}/image/{}.jpg".format(mod, frame)


def is_color_ir(img):
    """True for the pseudo-colour (palette) IR frames that never appear in the training set."""
    a = np.asarray(img.resize((160, 128)), dtype=np.int16)
    nb = a.max(2) > 15
    if not nb.any():
        return False
    return float((a.max(2) - a.min(2))[nb].mean()) > 20.0


def nonblack_mask(arr, thr=8):
    """arr: HxWx3 uint8. De-identified frames are pure black outside the annotated modules."""
    return arr.max(axis=2) > thr
