"""Rebuild IR scores from previously computed group-held-out and test model_v2 caches."""
import argparse
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'model_v2'))
import ensemble


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache', type=Path, help='model_v2 cache containing oof, votes, test and test_votes')
    args = parser.parse_args()
    data = {}
    for split, folder, votes, expected in [('train','oof','votes',1046), ('test','test','test_votes',696)]:
        frames = {}
        for path in sorted((args.cache/folder).glob('*_IR.npz')):
            frame = path.stem.removesuffix('_IR')
            polygons, fields = ensemble.get_scene(args.cache/folder,args.cache/votes,frame)
            scores, _ = ensemble.combine(polygons,fields)
            frames[frame] = [[p.round(3).tolist(),float(s),float(error)]
                             for p,s,error in zip(polygons[1],scores[1],fields[1]['unreliable'])]
        if len(frames)!=expected:
            raise ValueError(f'Missing {split} predictions: found {len(frames)} of {expected}')
        data[split] = frames
    path = HERE/'expert_scores.json.gz'
    tmp = path.with_suffix('.tmp')
    with gzip.open(tmp,'wt',encoding='utf-8') as handle:
        json.dump(data,handle,separators=(',',':'),allow_nan=False)
    tmp.replace(path)


if __name__ == '__main__':
    main()
