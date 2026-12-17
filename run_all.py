"""
AI CUP 2026 solar-panel defects - one command from test photos to the final submission file.

  1. main model (v16):      predict.py   -> v16 JSON (panel polygons, crack / hotspot / normal, reason sentences)
                            On the complete official 696-pair test set this reproduces the released v16 byte for byte.
  2. small modules are never cracks      (postprocess.step2_small_crack)
  3. colour IR photos: add bright spots  (postprocess.step3_colour_spots)

Usage (inside the v16_pipeline folder):
  python run_all.py --input /path/to/test_set --output submission.json [--device cuda]
  --input is the folder that holds test/EO/image and test/IR/image (or EO/ and IR/), exactly as for predict.py.
"""
import argparse, collections, hashlib, json, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from io_utils import read_pairs, released_inputs    # pairing rules -> same photos, same keys
import postprocess as PP
import step1_v16

V16_SHA = '969dc7ddf9e28e1f6cfe2145e651052e84cf59aaffbf21882aa595c348765a70'      # released v16 (public 0.7624)
FINAL_SHA = 'ffb98981d1f3727a6dc0e7a3730da1da1389b5a7998942401e3d1999078b5e49'   # submitted final file (public 0.8241668)
SUBMITTED = HERE / 'results' / 'submitted_final_0.8241668.json'                      # copy of that file, for the comparison


def sha(path):
    with open(path, 'rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input', required=True, type=Path); ap.add_argument('--output', required=True, type=Path)
    ap.add_argument('--device', default='auto'); ap.add_argument('--workers', type=int, default=7)
    ap.add_argument('--v16', type=Path, help='skip step 1 and use this v16 JSON (e.g. results/retained_v16_resnet18.json)')
    a = ap.parse_args()
    pairs = read_pairs(a.input)
    print(f'{len(pairs)} EO/IR photo pairs', flush=True)
    out = a.output.resolve(); out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        v16 = a.v16
        if v16 is None:
            v16 = Path(tmp) / 'v16.json'
            if released_inputs(pairs):     # complete official test set: recompute the released v16 (step1_v16.py)
                print('step 1: main model v16 on the official test set (step1_v16.py)', flush=True)
                subprocess.run([sys.executable, str(HERE / 'step1_v16.py'), '--input', str(a.input), '--output', str(v16)],
                               check=True, cwd=HERE)
            else:                          # other photos: new-image inference
                print('step 1: main model on new photos (predict.py)', flush=True)
                subprocess.run([sys.executable, str(HERE / 'predict.py'), '--input', str(a.input), '--output', str(v16),
                                '--device', a.device], check=True, cwd=HERE)
        s = sha(v16)
        print(f'step 1 output SHA-256 {s}' + ('  (= released v16)' if s == V16_SHA else '  (differs from released v16)'), flush=True)
        D = json.load(open(v16, encoding='utf-8'))
    n2 = PP.step2_small_crack(D)
    print(f'step 2: {n2} small-module cracks -> solar_panel', flush=True)
    ir_paths = {p.key('IR'): p.ir for p in pairs}
    nc, added, reason = PP.step3_colour_spots(D, None, workers=a.workers, ir_paths=ir_paths)
    print(f'step 3: {nc} colour IR photos, {len(added)} hotspots added in {len({k for k, _, _ in added})} photos', flush=True)
    json.dump(D, open(out, 'w', encoding='utf-8'), ensure_ascii=False)
    cnt = collections.Counter((k.split('/')[1], s['label']) for k, L in D.items() for s in L)
    print('labels:', dict(cnt))
    s = sha(out); print(f'final SHA-256 {s}' + ('  (= submitted final file)' if s == FINAL_SHA else '  (differs from submitted final file)'))
    if s != FINAL_SHA and SUBMITTED.exists() and sha(SUBMITTED) == FINAL_SHA:
        step1_v16.compare(out, SUBMITTED, 'final file vs submitted final file')
    print('->', out)


if __name__ == '__main__':
    main()
