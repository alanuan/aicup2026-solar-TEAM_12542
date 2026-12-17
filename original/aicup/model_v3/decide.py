"""Stage 2: turn cached modules (extract.py) + defect CNN scores (score_defects.py) into labels,
reasons and a submission. With --validate it scores held-out training frames with the local
re-implementation of the official metric.

    python decide.py --cache output/cache_test.pkl --out output/submission_v3.json
    python decide.py --cache output/cache_foldA.pkl --validate --exclude G02,G05,G06,G07,G11,G12
"""
import argparse
import json
import os
import pickle
import subprocess
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

import classifier
import common
import metric

REASONS = {
    "crack_surface": "模組面板局部破裂，損傷位於表面。",
    "crack_conductive": "該模組板破損，裂縫波及內部導電結構。",
    "crack_impact": "模組表面出現明顯裂紋，推測為外部物理衝擊所造成。",
    "hot_microcrack": "推測模組內部存在隱裂或電性異常，導致該區域電阻偏高而發熱。",
    "hot_bypass": "可能為旁路二極體故障或電池串內部斷路，使該區工作異常。",
    "hot_breakage": "推測為模組板破裂造成導電路徑受損及局部電阻增加，進而產生異常發熱。",
}


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fit_models(exclude, no_cnn=False):
    """GBM on features (excluding groups) + logistic stacker on group-OOF [gbm, cnn]."""
    d = classifier.load()
    names = list(d["names"])
    out = {"names": names, "no_cnn": no_cnn}
    for mod in ("EO", "IR"):
        X, y, g = d[mod + "_X"], d[mod + "_y"], d[mod + "_g"]
        keep = ~np.isin(g, list(exclude))
        out[mod + "_gbm"] = classifier.fit(X[keep], y[keep], g[keep], "gbm")
        if no_cnn:
            continue
        # stacker from OOF predictions of both models on the cached subset
        oofg = np.load(os.path.join(common.OUT, "oof4_gbm_%s.npy" % mod))
        oc = np.load(os.path.join(common.OUT, "defect_oof_%s.npz" % mod), allow_pickle=True)
        row = {(f, k): i for i, (f, k) in enumerate(zip(d[mod + "_f"], d[mod + "_k"]))}
        idx = np.array([row[(f, int(k))] for f, k in zip(oc["frame"], oc["k"])])
        Z = np.stack([logit(oofg[idx]), logit(oc["p"])], 1)
        yy = oc["y"]; gg = oc["group"]
        keep = ~np.isin(gg, list(exclude))
        w = classifier.weights(yy[keep], gg[keep])
        st = LogisticRegression(C=1.0).fit(Z[keep], yy[keep], sample_weight=w)
        out[mod + "_stack"] = st
        print(mod, "stacker coef", st.coef_.round(3), st.intercept_.round(3))
    return out


FAMILY_LABELS = {"EO": {"G01": "crack_surface", "G04": "crack_conductive", "G07": "crack_impact"},
                 "IR": {"G01": "hot_microcrack", "G02": "hot_microcrack", "G03": "hot_bypass", "G04": "hot_breakage"}}
UNIVERSAL = {"EO": "crack_surface", "IR": "hot_microcrack"}


def fit_family(exclude):
    """Which training reason family does an anomaly look like? (logistic regression on features)"""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    d = classifier.load()
    out = {}
    for mod in ("EO", "IR"):
        X, y, g = d[mod + "_X"], d[mod + "_y"], d[mod + "_g"]
        m = (y == 1) & ~np.isin(g, list(exclude))
        lab = np.array([FAMILY_LABELS[mod][x] for x in g[m]])
        if len(set(lab)) < 2:
            out[mod] = None; continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced"))
        out[mod] = clf.fit(X[m], lab)
    return out


def family_of(models, mod, f, default):
    clf = models.get("family", {}).get(mod)
    if clf is None:
        return default
    pr = clf.predict_proba(f[None])[0]
    i = int(np.argmax(pr))
    return clf.classes_[i] if pr[i] >= FAMILY_CONF else default


FAMILY_CONF = 0.8


def site_family(models, frame, mod):
    """Reason family of the training site this frame clearly belongs to, else None."""
    m = models.get("site", {}).get(frame)
    if not m or m["sim"] <= 0.8:
        return None
    return FAMILY_LABELS[mod].get(m["group"])


def module_probs(models, mod, F_, cnn):
    if len(F_) == 0:
        return np.zeros(0)
    pg = models[mod + "_gbm"].predict_proba(F_)[:, 1]
    how = models["mode"][mod]
    if models.get("no_cnn") or how == "gbm":
        return pg
    if how == "cnn":
        return np.asarray(cnn, float)
    Z = np.stack([logit(pg), logit(cnn)], 1)
    return models[mod + "_stack"].predict_proba(Z)[:, 1]


MIN_CRACK_SIDE = 70.0


def short_side(poly):
    import anomaly
    q = anomaly.quad_of(poly)
    return float(min(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0])))


def _select(p, t, cap, score=None):
    score = p if score is None else score
    sel = p >= t
    if cap and sel.sum() > cap:
        keep = np.argsort(-np.where(sel, score, -1.0))[:cap]
        sel = np.zeros_like(sel); sel[keep] = True
    return sel


def decide_frame(rec, models, policy):
    """policy keys: eo_thr, eo_cap (other sites); eo_new_mode (cnn|joint|union), eo_thr_new, eo_cap_new,
    joint_eo, joint_ir (new site, joint EO+IR rule); ir_thr, ir_cap, ir_thr_new, ir_cap_new;
    cross_sentences (use crack/hotspot co-location to pick the 'breakage' reason family)."""
    new = bool(rec.get("ir_color"))
    P = {}
    for mod in ("EO", "IR"):
        if "_P" in rec and mod in rec["_P"]:
            P[mod] = rec["_P"][mod]
        else:
            P[mod] = module_probs(models, mod, rec[mod]["F"], np.asarray(rec[mod].get("cnn", np.zeros(len(rec[mod]["polys"])))))
    # every training crack sits on a module with short side >= 200 px; on tiny distant modules
    # (G02-like, < MIN_CRACK_SIDE) the up-sampled crop is too blurry to judge, so no crack there
    if len(P["EO"]):
        side = np.array([short_side(p) for p in rec["EO"]["polys"]])
        P["EO"] = np.where(side >= MIN_CRACK_SIDE, P["EO"], 0.0)
    corr = rec["corr"]
    ir_best = np.full(len(P["EO"]), -1.0)  # best IR hotspot probability on the matching module
    for i, k in enumerate(corr):
        if k >= 0:
            ir_best[k] = max(ir_best[k], P["IR"][i])
    is_anom = {}
    if new:
        is_anom["IR"] = _select(P["IR"], policy["ir_thr_new"], policy["ir_cap_new"])
    else:
        is_anom["IR"] = _select(P["IR"], policy["ir_thr"], policy["ir_cap"])
    if not new:
        is_anom["EO"] = _select(P["EO"], policy["eo_thr"], policy["eo_cap"])
    else:
        mode = policy["eo_new_mode"]
        cnn_sel = _select(P["EO"], policy["eo_thr_new"], policy["eo_cap"])
        joint_ok = (P["EO"] >= policy["joint_eo"]) & (ir_best >= policy["joint_ir"])
        joint_sel = _select(joint_ok.astype(float), 0.5, policy["eo_cap_new"], score=P["EO"] * np.maximum(ir_best, 0))
        is_anom["EO"] = {"cnn": cnn_sel, "joint": joint_sel, "union": cnn_sel | joint_sel}[mode]
    ir_of_eo = {}
    for i, k in enumerate(corr):
        if k >= 0 and is_anom["IR"][i]:
            ir_of_eo[k] = True
    out = {"EO": [], "IR": []}
    for k, poly in enumerate(rec["EO"]["polys"]):
        if is_anom["EO"][k]:
            fam = site_family(models, rec["frame"], "EO")
            if fam is None:
                fam = "crack_conductive" if (policy["cross_sentences"] and ir_of_eo.get(k)) else UNIVERSAL["EO"]
            out["EO"].append({"label": "crack", "points": poly, "reason": REASONS[fam], "_p": float(P["EO"][k]),
                              "_ir": float(ir_best[k]), "_fam": fam})
        else:
            out["EO"].append({"label": "solar_panel", "points": poly, "_p": float(P["EO"][k]), "_ir": float(ir_best[k])})
    for i, poly in enumerate(rec["IR"]["polys"]):
        if is_anom["IR"][i]:
            fam = site_family(models, rec["frame"], "IR")
            if fam is None:
                fam = "hot_breakage" if (policy["cross_sentences"] and corr[i] >= 0 and is_anom["EO"][corr[i]]) else UNIVERSAL["IR"]
            out["IR"].append({"label": "hotspot", "points": poly, "reason": REASONS[fam], "_p": float(P["IR"][i]), "_fam": fam})
        else:
            out["IR"].append({"label": "solar_panel", "points": poly, "_p": float(P["IR"][i])})
    return out


def clean(objs):
    return [{k: v for k, v in o.items() if not k.startswith("_")} for o in objs]


def validate(recs, preds):
    """Official TIoU on held-out training frames + text proxy (training reason families as refs)."""
    gt, pr = {}, {}
    for rec in recs:
        fr = rec["frame"]
        for mod in ("EO", "IR"):
            key = mod + "/" + fr
            gt[key] = [{"label": s["label"], "points": s["points"], "reason": s.get("reason")} for s in common.load_shapes(mod, fr)]
            pr[key] = preds[key]
    sc = metric.score(gt, pr)
    print("F1_TIoU %.4f  " % sc["F1_TIoU"] + "  ".join("%s %.4f" % kv for kv in sc["classes"].items()))
    for c, (ng, npd, r, s) in sc["sums"].items():
        print("   %-12s GT %6d  pred %6d  R %.3f  P %.3f" % (c, ng, npd, r / max(ng, 1), s / max(npd, 1)))
    print("   anomaly matches (IoU>=0.5):", len(sc["matches"]))
    text_proxy(sc, gt)
    return sc


def text_proxy(sc, gt):
    """F1_TEXT estimate: categories = training reason families, refs = that family's training sentences.
    Optimistic if the hidden references are the same pool; a lower bound is printed with self-matches removed."""
    import text_scores
    fams = text_scores.families()
    fam_of = {r: f for f, v in fams.items() for r in v}
    present = {fam_of[o["reason"].strip()] for v in gt.values() for o in v if o["label"] != "solar_panel"}
    by = {f: [] for f in present}
    pairs = []
    for key, g, p, iou in sc["matches"]:
        f = fam_of[g["reason"].strip()]
        pairs.append((f, (p.get("reason") or "").strip()))
    sc_ = text_scores.scorer()
    fts = []
    for loo in (False, True):
        by = {f: [] for f in present}
        for f, r in pairs:
            refs = [x for x in fams[f] if not (loo and x == r)]
            if not r:
                by[f].append(0.0); continue
            _, _, F1 = sc_.score([r], [refs])
            by[f].append(float(F1.item()))
        means = {f: (np.mean(v) if v else None) for f, v in by.items()}
        ft, raw = metric.f1_text_from_category_means(means)
        fts.append(ft)
        tag = "self-match removed" if loo else "refs = training pool"
        print("   text proxy (%s): F1_TEXT %.3f raw %.3f  " % (tag, ft, raw) +
              "  ".join("%s:%s" % (f, "none" if m is None else "%.2f(n=%d)" % (m, len(by[f]))) for f, m in sorted(means.items())))
    tiou = sc["F1_TIoU"]
    print("   => local total score (text optimistic / conservative): %.4f / %.4f" % (0.7 * tiou + 0.3 * fts[0], 0.7 * tiou + 0.3 * fts[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", default=os.path.join(common.OUT, "submission_v3.json"))
    ap.add_argument("--raw", default="")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--exclude", default="")
    ap.add_argument("--thr-eo", type=float, default=0.99)
    ap.add_argument("--thr-ir", type=float, default=0.99)
    ap.add_argument("--thr-eo-new", type=float, default=0.9999)
    ap.add_argument("--max-eo", type=int, default=1)
    ap.add_argument("--max-ir", type=int, default=3)
    ap.add_argument("--thr-ir-new", type=float, default=None, help="IR threshold on the unseen site (default --thr-ir)")
    ap.add_argument("--max-ir-new", type=int, default=None, help="IR per-frame cap on the unseen site (default --max-ir)")
    ap.add_argument("--eo-new-mode", default="cnn", choices=["cnn", "joint", "union"])
    ap.add_argument("--max-eo-new", type=int, default=3, help="per-frame cap of the joint EO+IR crack rule")
    ap.add_argument("--joint-eo", type=float, default=0.9)
    ap.add_argument("--joint-ir", type=float, default=0.9)
    ap.add_argument("--cross-sentences", type=int, default=1)
    ap.add_argument("--track", default="", help="track.py output: average anomaly logits over matched views")
    ap.add_argument("--track-mods", default="EO,IR")
    ap.add_argument("--track-self", type=float, default=1.0)
    ap.add_argument("--track-scope", default="old", choices=["old", "all"])
    ap.add_argument("--mode-eo", default="cnn", choices=["cnn", "gbm", "stack"])
    ap.add_argument("--mode-ir", default="stack", choices=["cnn", "gbm", "stack"])
    ap.add_argument("--no-cnn", action="store_true")
    ap.add_argument("--site", default="", help="scene_match.py output (reason family from matching training site)")
    a = ap.parse_args()
    with open(a.cache, "rb") as f:
        recs = pickle.load(f)
    models = fit_models(set(filter(None, a.exclude.split(","))), a.no_cnn)
    models["mode"] = {"EO": a.mode_eo, "IR": a.mode_ir}
    models["family"] = fit_family(set(filter(None, a.exclude.split(","))))
    models["site"] = json.load(open(a.site)) if a.site else {}
    policy = {"eo_thr": a.thr_eo, "eo_cap": a.max_eo, "eo_new_mode": a.eo_new_mode, "eo_thr_new": a.thr_eo_new,
              "eo_cap_new": a.max_eo_new, "joint_eo": a.joint_eo, "joint_ir": a.joint_ir,
              "ir_thr": a.thr_ir, "ir_cap": a.max_ir,
              "ir_thr_new": a.thr_ir if a.thr_ir_new is None else a.thr_ir_new,
              "ir_cap_new": a.max_ir if a.max_ir_new is None else a.max_ir_new,
              "cross_sentences": bool(a.cross_sentences)}
    if a.track:
        import track
        tr = pickle.load(open(a.track, "rb"))
        for mod in ("EO", "IR"):
            if mod not in a.track_mods:
                continue
            P = {r["frame"]: module_probs(models, mod, r[mod]["F"], np.asarray(r[mod].get("cnn", np.zeros(len(r[mod]["polys"])))))
                 for r in recs}
            S = track.smooth(P, tr["links"], tr["neighbours"], mod, a.track_self)
            for r in recs:
                # on the unseen site the long regular strips make frame-to-frame registration slip by
                # one module (only 26% of confident hotspots stay confident on the matched module,
                # vs 83% on the other sites), so smoothing is restricted to the other sites there
                use = a.track_scope == "all" or not r.get("ir_color")
                r.setdefault("_P", {})[mod] = S[r["frame"]] if use else P[r["frame"]]
    preds, raw = {}, {}
    for rec in recs:
        o = decide_frame(rec, models, policy)
        for mod in ("EO", "IR"):
            key = (mod + "/" + rec["frame"]) if a.validate else common.test_key(mod, rec["frame"])
            raw[key] = o[mod]
            preds[key] = clean(o[mod])
    if a.raw:
        with open(a.raw, "w", encoding="utf-8") as f:
            json.dump(raw, f, ensure_ascii=False, allow_nan=False)
    if a.validate:
        validate(recs, preds)
        return
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(preds, f, ensure_ascii=False, allow_nan=False)
    n = {c: sum(o["label"] == c for v in preds.values() for o in v) for c in ("solar_panel", "crack", "hotspot")}
    fams = {}
    for v in raw.values():
        for o in v:
            if "_fam" in o:
                fams[o["_fam"]] = fams.get(o["_fam"], 0) + 1
    print("wrote", a.out, n, fams)
    subprocess.run([sys.executable, os.path.join(common.KIT, "make_submission.py"), "--check", a.out], check=False)


if __name__ == "__main__":
    main()
