"""BERTScore (official settings) of candidate reasons against each training reason family.

Families are the sentence pools found in the training labels. A candidate taken from a family is
scored against that family with itself removed (leave-one-out) to avoid a trivial 1.0.
"""
import collections, json, os, sys
import numpy as np
import common

FAMILY_OF_GROUP = {("EO", "G01"): "crack_surface", ("EO", "G04"): "crack_conductive", ("EO", "G07"): "crack_impact",
                   ("IR", "G01"): "hot_microcrack", ("IR", "G02"): "hot_microcrack", ("IR", "G03"): "hot_bypass",
                   ("IR", "G04"): "hot_breakage"}


def families():
    grp = common.groups()
    fam = collections.defaultdict(set)
    for mod in ("EO", "IR"):
        for fr in common.train_frames():
            for s in common.load_shapes(mod, fr):
                if s["label"] != "solar_panel":
                    fam[FAMILY_OF_GROUP[(mod, grp[fr])]].add(s["reason"].strip())
    return {k: sorted(v) for k, v in fam.items()}


_scorer = None


def scorer():
    global _scorer
    if _scorer is None:
        from bert_score import BERTScorer
        _scorer = BERTScorer(model_type="bert-base-chinese", num_layers=8, lang="zh", rescale_with_baseline=True)
    return _scorer


def score_matrix(cands, fams):
    """Returns {family: array(len(cands))} of max rescaled F1 over that family's refs (leave-one-out)."""
    sc = scorer()
    out = {}
    for f, refs in fams.items():
        flat_c, flat_r, owner = [], [], []
        for i, c in enumerate(cands):
            for r in refs:
                if r == c:
                    continue
                flat_c.append(c); flat_r.append(r); owner.append(i)
        _, _, F1 = sc.score(flat_c, flat_r, batch_size=128)
        F1 = F1.numpy(); owner = np.array(owner)
        best = np.full(len(cands), -9.0)
        np.maximum.at(best, owner, F1)
        out[f] = best
    return out


if __name__ == "__main__":
    fams = families()
    cands = sorted({r for v in fams.values() for r in v})
    print({k: len(v) for k, v in fams.items()}, "candidates", len(cands), flush=True)
    M = score_matrix(cands, fams)
    src = {c: [f for f, v in fams.items() if c in v] for c in cands}
    rows = [{"sentence": c, "family": src[c], **{f: float(M[f][i]) for f in M}} for i, c in enumerate(cands)]
    os.makedirs(common.OUT, exist_ok=True)
    json.dump({"families": fams, "rows": rows}, open(os.path.join(common.OUT, "text_matrix.json"), "w"), ensure_ascii=False, indent=1)
    names = sorted(M)
    print("family x family: mean of best-in-family candidates")
    for f in names:
        idx = [i for i, c in enumerate(cands) if f in src[c]]
        print("%-18s" % f, " ".join("%s=%.2f" % (g[:9], np.max(M[g][idx])) for g in names))
