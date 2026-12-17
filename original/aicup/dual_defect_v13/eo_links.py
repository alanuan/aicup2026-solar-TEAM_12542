"""Build EO test correspondences with the same SIFT checks as the archived train edges."""
from pathlib import Path
import sys
import json
import gzip
from collections import defaultdict
import pickle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/'crack_multiview'))
import multiview

def main():
    polygons = {r['frame']: r['EO']['polys'] for r in pickle.load(open(ROOT/'model_v3/output/cache_test.pkl', 'rb')) if r['ir_color']}
    rows = defaultdict(list)
    for m in map(json.loads, open(ROOT/'model_v3/vlm_pack/meta.jsonl')):
        if m['split'] == 'test' and m['mod'] == 'EO' and m['frame'] in polygons:
            f, k = m['frame'], m['k']
            rows[f].append(dict(k=k, poly=polygons[f][k]))
    frames = [dict(frame=f, rows=rows[f]) for f in sorted(polygons)]
    links = multiview.build_links(frames, 'test', 4, neighbour_count=24)
    with gzip.open(HERE/'eo_test_links.json.gz','wt') as stream:
        json.dump(links, stream)
    print(len(links), flush=True)

if __name__ == '__main__':
    main()
