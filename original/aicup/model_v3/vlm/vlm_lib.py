"""Shared code for the VLM stage (runs on the GPU server; also smoke-testable on a Mac).

Scoring = probability of answering "Yes" (one forward pass, no generation).
Fine-tuning = LoRA on the language model, loss only on the answer token.
"""
import json
import math
import os
import random

import numpy as np
import torch
from PIL import Image

PROMPTS = {
    "EO": ("This is an aerial visible-light photo of photovoltaic modules. Look only at the module outlined in green. "
           "Is this module physically damaged, for example cracked or shattered glass, broken cells, chipped or "
           "burnt areas, or impact damage? Ordinary dust, shadows and sun glare are not damage. "
           "Answer with Yes or No."),
    "IR": ("This is an aerial thermal infrared image of photovoltaic modules; brighter or whiter means hotter. "
           "Look only at the module outlined in green. Does this module contain an abnormal hot spot, i.e. a "
           "localized cell, patch or substring band that is clearly hotter than the rest of this module and than "
           "the neighbouring modules? A whole module being uniformly a bit warmer is not a hot spot. "
           "Answer with Yes or No."),
}


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(name, lora=None, max_pixels=448 * 448):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    dev = device()
    kw = {"torch_dtype": torch.bfloat16}
    if dev.type == "cuda":
        kw["attn_implementation"] = "sdpa"
    model = AutoModelForImageTextToText.from_pretrained(name, **kw).to(dev)
    proc = AutoProcessor.from_pretrained(name, min_pixels=64 * 28 * 28, max_pixels=max_pixels)
    if lora:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, lora)
    model.eval()
    return model, proc


def yes_no_ids(proc):
    tok = proc.tokenizer
    yes = [tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", " Yes", "yes")]
    no = [tok.encode(w, add_special_tokens=False)[0] for w in ("No", " No", "no")]
    return sorted(set(yes)), sorted(set(no))


def build_text(proc, mod, answer=None):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPTS[mod]}]}]
    if answer is None:
        return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    msgs.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)


def read_meta(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


@torch.no_grad()
def score(model, proc, items, crop_dir, batch=8, log_every=200):
    """items: meta dicts (need 'file', 'mod'). Returns list of P(yes)."""
    dev = next(model.parameters()).device
    yes, no = yes_no_ids(proc)
    proc.tokenizer.padding_side = "left"
    out = []
    for s in range(0, len(items), batch):
        chunk = items[s:s + batch]
        texts = [build_text(proc, m["mod"]) for m in chunk]
        imgs = [Image.open(os.path.join(crop_dir, m["file"])).convert("RGB") for m in chunk]
        enc = proc(text=texts, images=imgs, return_tensors="pt", padding=True).to(dev)
        logits = model(**enc).logits[:, -1, :].float()
        ly = torch.logsumexp(logits[:, yes], 1); ln = torch.logsumexp(logits[:, no], 1)
        out.extend(torch.sigmoid(ly - ln).cpu().tolist())
        if log_every and (s // batch) % max(1, log_every // batch) == 0:
            print("  scored %d/%d" % (s + len(chunk), len(items)), flush=True)
    return out


def finetune(name, items, crop_dir, out_dir, steps=1500, batch=2, accum=8, lr=1e-4, r=16, seed=0, log_every=25):
    """LoRA fine-tune on yes/no answers. items: train meta dicts with 'label'."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor
    torch.manual_seed(seed); rng = random.Random(seed)
    dev = device()
    kw = {"torch_dtype": torch.bfloat16}
    if dev.type == "cuda":
        kw["attn_implementation"] = "sdpa"
    model = AutoModelForImageTextToText.from_pretrained(name, **kw).to(dev)
    proc = AutoProcessor.from_pretrained(name, min_pixels=64 * 28 * 28, max_pixels=448 * 448)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    cfg = LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05, task_type="CAUSAL_LM",
                     target_modules=r"^(?!.*visual).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    # balanced sampling: each (modality, group, label, kind) cluster weighted by 1/sqrt(size)
    clusters = {}
    for i, m in enumerate(items):
        clusters.setdefault((m["mod"], m["group"], m["label"], m["kind"]), []).append(i)
    w = np.zeros(len(items))
    for key, idx in clusters.items():
        w[idx] = 1.0 / math.sqrt(len(idx))
    # equalise total weight of positives and negatives per modality
    for mod in ("EO", "IR"):
        for lab in (0, 1):
            sel = [i for i, m in enumerate(items) if m["mod"] == mod and m["label"] == lab]
            if sel:
                w[sel] /= w[sel].sum()
    w /= w.sum()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    proc.tokenizer.padding_side = "right"
    model.train()
    nprng = np.random.default_rng(seed)
    run = 0.0
    for step in range(steps):
        for _ in range(accum):
            idx = nprng.choice(len(items), size=batch, p=w)
            chunk = [items[i] for i in idx]
            imgs = []
            for m in chunk:
                im = Image.open(os.path.join(crop_dir, m["file"])).convert("RGB")
                if rng.random() < 0.5:
                    im = im.transpose(Image.FLIP_LEFT_RIGHT)
                imgs.append(im)
            full = [build_text(proc, m["mod"], "Yes" if m["label"] else "No") for m in chunk]
            prompt = [build_text(proc, m["mod"]) for m in chunk]
            enc = proc(text=full, images=imgs, return_tensors="pt", padding=True)
            penc = proc(text=prompt, images=imgs, return_tensors="pt", padding=True)
            labels = enc["input_ids"].clone()
            for b in range(len(chunk)):
                plen = int(penc["attention_mask"][b].sum())
                labels[b, :plen] = -100
                labels[b, enc["attention_mask"][b] == 0] = -100
            enc = enc.to(dev); labels = labels.to(dev)
            loss = model(**enc, labels=labels).loss / accum
            loss.backward()
            run += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if step % log_every == 0 or step == steps - 1:
            print("  step %d/%d loss %.4f" % (step, steps, run / (log_every if step else 1)), flush=True)
            run = 0.0
    model.save_pretrained(out_dir)
    print("saved LoRA to", out_dir)
    return out_dir


def auc(y, p):
    y = np.asarray(y); p = np.asarray(p)
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def report(items, probs, title):
    lines = ["== " + title]
    for mod in ("EO", "IR"):
        sel = [i for i, m in enumerate(items) if m["mod"] == mod]
        if not sel:
            continue
        y = [items[i]["label"] for i in sel]; p = [probs[i] for i in sel]
        lines.append("%s all: n=%d pos=%d AUC %.3f" % (mod, len(sel), sum(y), auc(y, p)))
        groups = sorted({items[i]["group"] for i in sel if items[i]["label"] == 1})
        for g in groups:
            gs = [i for i in sel if items[i]["group"] == g]
            yy = [items[i]["label"] for i in gs]; pp = [probs[i] for i in gs]
            real = [i for i in gs if items[i]["kind"] in ("real", "hard", "random")]
            yr = [items[i]["label"] for i in real]; pr = [probs[i] for i in real]
            lines.append("   %s: n=%d pos=%d AUC %.3f (real only %.3f)" % (g, len(gs), sum(yy), auc(yy, pp), auc(yr, pr)))
        hard = [i for i in sel if items[i]["kind"] in ("real", "hard")]
        lines.append("   real anomalies vs hard negatives: AUC %.3f" % auc([items[i]["label"] for i in hard], [probs[i] for i in hard]))
    txt = "\n".join(lines)
    print(txt, flush=True)
    return txt
