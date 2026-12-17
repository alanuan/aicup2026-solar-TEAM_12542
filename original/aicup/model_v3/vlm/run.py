"""VLM stage orchestrator (GPU server).

  zeroshot : score every train + test crop with the base model
  foldA/B  : LoRA fine-tune without one half of the training groups, score that half (generalisation check)
  full     : LoRA fine-tune on all training crops, score the test candidates

    python run.py --stage all
"""
import argparse
import json
import os
import time

import vlm_lib as L

FOLDS = {"A": ["G02", "G05", "G06", "G07", "G11", "G12"], "B": ["G01", "G03", "G04", "G08", "G09", "G10"]}
HERE = os.path.dirname(os.path.abspath(__file__))


def save(path, items, probs):
    with open(path, "w", encoding="utf-8") as f:
        for m, p in zip(items, probs):
            f.write(json.dumps({"id": m["id"], "p": p}) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL", "Qwen/Qwen2.5-VL-7B-Instruct"))
    ap.add_argument("--stage", default="all", help="comma list of zeroshot,foldA,foldB,full or all")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--score-batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: use only N items per split")
    ap.add_argument("--crops", default=os.path.join(HERE, "crops"))
    ap.add_argument("--meta", default=os.path.join(HERE, "meta.jsonl"))
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    a = ap.parse_args()
    stages = ["zeroshot", "foldA", "foldB", "full"] if a.stage == "all" else a.stage.split(",")
    os.makedirs(a.out, exist_ok=True)
    meta = L.read_meta(a.meta)
    train = [m for m in meta if m["split"] == "train"]
    test = [m for m in meta if m["split"] == "test"]
    if a.limit:
        import random
        rnd = random.Random(0)
        pos = [m for m in train if m["label"] == 1]; neg = [m for m in train if m["label"] == 0]
        train = rnd.sample(pos, min(len(pos), a.limit // 2)) + rnd.sample(neg, min(len(neg), a.limit // 2))
        test = test[:a.limit]
    print("model", a.model, "| train crops", len(train), "| test crops", len(test), "| stages", stages, flush=True)
    reports = []
    t0 = time.time()
    if "zeroshot" in stages:
        model, proc = L.load_model(a.model)
        p = L.score(model, proc, train, a.crops, a.score_batch)
        save(os.path.join(a.out, "zeroshot_train.jsonl"), train, p)
        reports.append(L.report(train, p, "zero-shot, all training crops"))
        p = L.score(model, proc, test, a.crops, a.score_batch)
        save(os.path.join(a.out, "zeroshot_test.jsonl"), test, p)
        del model
        print("zeroshot done %.0fs" % (time.time() - t0), flush=True)
    for fold in ("A", "B"):
        if "fold" + fold not in stages:
            continue
        hold = set(FOLDS[fold])
        tr = [m for m in train if m["group"] not in hold]
        te = [m for m in train if m["group"] in hold]
        lora = os.path.join(a.out, "lora_fold" + fold)
        L.finetune(a.model, tr, a.crops, lora, steps=a.steps, batch=a.batch, accum=a.accum)
        model, proc = L.load_model(a.model, lora=lora)
        p = L.score(model, proc, te, a.crops, a.score_batch)
        save(os.path.join(a.out, "fold%s_heldout.jsonl" % fold), te, p)
        reports.append(L.report(te, p, "fine-tuned without %s, scored on them" % ",".join(sorted(hold))))
        del model
        print("fold %s done %.0fs" % (fold, time.time() - t0), flush=True)
    if "full" in stages:
        lora = os.path.join(a.out, "lora_full")
        L.finetune(a.model, train, a.crops, lora, steps=a.steps, batch=a.batch, accum=a.accum)
        model, proc = L.load_model(a.model, lora=lora)
        p = L.score(model, proc, test, a.crops, a.score_batch)
        save(os.path.join(a.out, "full_test.jsonl"), test, p)
        print("full done %.0fs" % (time.time() - t0), flush=True)
    with open(os.path.join(a.out, "report.txt"), "w", encoding="utf-8") as f:
        f.write("\n\n".join(reports) + "\n")
    print("ALL DONE in %.0f min" % ((time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
