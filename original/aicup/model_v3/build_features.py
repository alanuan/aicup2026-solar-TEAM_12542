"""Compute per-module anomaly features on training GT polygons (cached to output/feat_train_gt.npz)."""
import os, sys, time
import numpy as np
import common, anomaly


def main(step=1):
    grp = common.groups()
    frames = common.train_frames()[::step]
    rows = {"EO": [], "IR": []}
    t0 = time.time()
    for i, fr in enumerate(frames):
        for mod in ("EO", "IR"):
            shapes = common.load_shapes(mod, fr)
            arr = np.asarray(common.load_image("train", mod, fr))
            F_, names, _ = anomaly.frame_features(arr, [s["points"] for s in shapes], mod)
            for k, s in enumerate(shapes):
                rows[mod].append((F_[k], int(s["label"] != "solar_panel"), grp[fr], fr, k, s.get("reason") or ""))
        if i % 100 == 0:
            print(i, len(frames), "%.0fs" % (time.time() - t0), flush=True)
    out = {}
    for mod in rows:
        r = rows[mod]
        out[mod + "_X"] = np.stack([x[0] for x in r]); out[mod + "_y"] = np.array([x[1] for x in r])
        out[mod + "_g"] = np.array([x[2] for x in r]); out[mod + "_f"] = np.array([x[3] for x in r])
        out[mod + "_k"] = np.array([x[4] for x in r]); out[mod + "_reason"] = np.array([x[5] for x in r])
    out["names"] = np.array(names)
    os.makedirs(common.OUT, exist_ok=True)
    np.savez_compressed(os.path.join(common.OUT, "feat_train_gt.npz"), **out)
    print("done", {m: len(rows[m]) for m in rows})


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
