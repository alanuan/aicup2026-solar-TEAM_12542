"""Build the small training-thumbnail reference used only for choosing reason families."""
import argparse
import csv
from pathlib import Path
import numpy as np
from io_utils import ROOT, PROJECT
from scene_match import thumb


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-data', required=True, type=Path)
    parser.add_argument('--groups', default=PROJECT/'SolarDefectDataset_supplement/train_groups.csv')
    parser.add_argument('--output', default=ROOT/'weights/scene_reference.npz')
    args = parser.parse_args()
    train = args.train_data/'train' if (args.train_data/'train').is_dir() else args.train_data
    with open(args.groups, encoding='utf-8-sig', newline='') as data:
        frames = sorted((row['frame_id'],row['group']) for row in csv.DictReader(data))
    np.savez_compressed(args.output, thumbnails=np.stack([thumb(train/'EO/image'/(f+'.jpg')) for f,_ in frames]),
                        groups=np.array([g for _,g in frames]), frames=np.array([f for f,_ in frames]))
