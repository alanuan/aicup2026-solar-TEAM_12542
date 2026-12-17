"""Stage 1b: add defect-CNN scores to an extract.py cache (needs the images again).

    python score_defects.py --cache output/cache_test.pkl --split test --eo output/defect_EO.pt --ir output/defect_IR.pt
"""
import argparse, pickle
import numpy as np
import torch
import common, defect_cnn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--eo", required=True)
    ap.add_argument("--ir", required=True)
    a = ap.parse_args()
    nets = {}
    for mod, path in (("EO", a.eo), ("IR", a.ir)):
        n = defect_cnn.Net(pretrained=False)
        n.load_state_dict(torch.load(path, map_location="cpu"))
        nets[mod] = n.to(defect_cnn.DEVICE).eval()
    with open(a.cache, "rb") as f:
        recs = pickle.load(f)
    for i, rec in enumerate(recs):
        for mod in ("EO", "IR"):
            polys = rec[mod]["polys"]
            if not polys:
                rec[mod]["cnn"] = np.zeros(0); continue
            arr = np.asarray(common.load_image(a.split, mod, rec["frame"]))
            C, T = defect_cnn.frame_modules(arr, polys, mod)
            rec[mod]["cnn"] = defect_cnn.score(nets[mod], C, np.repeat(T[None], len(C), 0))
        if i % 100 == 0:
            print(i, len(recs), flush=True)
    with open(a.cache, "wb") as f:
        pickle.dump(recs, f)
    print("scored", a.cache)


if __name__ == "__main__":
    main()
