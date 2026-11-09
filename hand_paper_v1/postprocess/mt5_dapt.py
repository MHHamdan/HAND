"""Domain-adaptive pre-training of mT5-small on READ historical German.

PAPER_NEAR_RECONSTRUCTION / RECONSTRUCTED_WITH_ASSUMPTION. v1 names a "Domain-Adaptive Pre-trained mT5" (v1:135), says the
adaptation "leveraged the READ 2016 dataset, which provides consistent ground truth across all structural levels" and that
fine-tuning was staged with the *second* stage on (HAND prediction, GT) pairs (v1:1097); stage 1 is never described and no
code, checkpoint or adapter survives. Reconstruction: continued pre-training with
mT5's native span-corruption objective on clean GT text of the **mT5-train scans only** (315), at line, paragraph and page
level; no OCR -> GT pairs.

  corpus    LINE / PARAGRAPH / PAGE units from the 315 mT5-train scans (provenance per unit, exact de-duplication, layout
            tokens removed, lines joined by a space), split by scan into DAPT-train and a DAPT-heldout (5 % of the scans,
            seeded) used only for the denoising loss; programmatic overlap checks against mT5-dev
  train     span corruption (T5: noise density 0.15, mean span 3, sentinels <extra_id_0..>), AdamW, linear decay;
            budget given in passes over the DAPT-train token count
  eval      held-out denoising loss, token reconstruction accuracy, accuracy on historical / diacritic / punctuation /
            capitalised-word target tokens, for vanilla and adapted checkpoints

    python -m hand_paper_v1.postprocess.mt5_dapt corpus
    python -m hand_paper_v1.postprocess.mt5_dapt train --name DAPT1 --passes 2
    python -m hand_paper_v1.postprocess.mt5_dapt eval --ckpt google/mt5-small --tag vanilla
"""
import argparse
import collections
import json
import math
import os
import pickle
import random
import re
import time

import numpy as np
import torch

from hand_paper_v1.postprocess.mt5_recovery import BASE, CK, OUT, _load
from hand_paper_v1.training.provenance import ROOT, sha256_file

DAPT_OUT = os.path.join(OUT, "dapt")
CORPUS = os.path.join(CK, "dapt_corpus_v1.json")
LAYOUT = "ⓟⓝⓢⓐⓑⓅⓃⓈⒶⒷ"
MAX_TOKENS = 512                                   # unit chunk cap (mT5 pre-training inputs ~568 raw tokens)


def _scans(part):
    return set(json.load(open(os.path.join(OUT, "splits", f"mt5_{part}_scans.json")))["scans"])


def cmd_corpus(a):
    from hand_paper_v1.config import load_config
    from hand_paper_v1.datasets.read2016 import FORMATTED, INTERNAL_SPLIT_DIR, READ2016Level, SETS, load_charset
    cfg, _ = load_config()
    cs = load_charset()
    train_scans, dev_scans = _scans("train"), _scans("dev")
    assert len(train_scans) == 315 and len(dev_scans) == 35 and not train_scans & dev_scans
    units = []
    lines = READ2016Level("line", "train", cfg, cs).items
    scan_lines, scan_order = collections.defaultdict(set), collections.defaultdict(list)
    for it in lines:
        sc = os.path.basename(it["scan_path"])
        scan_lines[sc].add(it["text"]); scan_order[sc].append(it["text"])
        units.append({"level": "line", "scan": sc, "text": it["text"]})
    p2s = json.load(open(os.path.join(INTERNAL_SPLIT_DIR, "paragraph_internal_dev_document_holdout.json")))["paragraph_to_scan"]
    for it in READ2016Level("paragraph", "train", cfg, cs).items:
        txt = " ".join(t for t in re.split("[" + LAYOUT + "\n]", it["text"]) if t.strip())
        units.append({"level": "paragraph", "scan": p2s[it["name"]], "text": " ".join(txt.split())})
    g = pickle.load(open(os.path.join(FORMATTED, SETS["single_page"], "labels.pkl"), "rb"))["ground_truth"]["train"]
    scans = sorted(scan_lines)
    for n in g:
        ls = [l["text"] for p in g[n]["pages"][0]["paragraphs"] for l in p["lines"]]
        sc = max(scans, key=lambda s: len(set(ls) & scan_lines[s]))
        assert len(set(ls) & scan_lines[sc]) / max(1, len(set(ls))) > 0.9
        txt = " ".join(t for t in re.split("[" + LAYOUT + "\n]", g[n]["text"]) if t.strip())
        units.append({"level": "page", "scan": sc, "text": " ".join(txt.split())})
    n_all = len(units)
    units = [u for u in units if u["scan"] in train_scans]           # mT5-train scans only
    dropped_dev = n_all - len(units)
    seen, dedup = set(), []
    for u in units:
        k = (u["level"], u["text"])
        if u["text"] and k not in seen:
            seen.add(k); dedup.append(u)
    rng = random.Random("dapt-heldout-0")
    held = set(rng.sample(sorted(train_scans), round(0.05 * len(train_scans))))
    for u in dedup:
        u["part"] = "heldout" if u["scan"] in held else "train"
    # leakage checks: no unit from a dev scan; no dev-scan line text contained in any unit
    dev_lines = {it["text"] for it in lines if os.path.basename(it["scan_path"]) in dev_scans}
    train_lines = {it["text"] for it in lines if os.path.basename(it["scan_path"]) in train_scans}
    dev_only = {t for t in dev_lines - train_lines if len(t) >= 15}
    shared = sum(any(t in u["text"] for t in dev_only) for u in dedup if u["level"] != "line")
    own = {sc: " ".join(v) for sc, v in scan_order.items()}         # lines in reading (XML) order
    foreign = sum(not all(w in own[u["scan"]] for w in u["text"].split()) for u in dedup if u["level"] != "line")
    shared_not_own = sum(any(t in u["text"] and t not in own[u["scan"]] for t in dev_only) for u in dedup if u["level"] != "line")
    codec, _ = _load(BASE, torch.device("cpu"))
    stats = {}
    for lvl in ("line", "paragraph", "page"):
        for part in ("train", "heldout"):
            us = [u for u in dedup if u["level"] == lvl and u["part"] == part]
            tok = [len(codec.encode(u["text"], 10 ** 6)) for u in us]
            stats[f"{lvl}_{part}"] = {"scans": len({u["scan"] for u in us}), "units": len(us),
                                       "characters": sum(len(u["text"]) for u in us),
                                       "words": sum(len(u["text"].split()) for u in us), "tokens": int(sum(tok)),
                                       "token_len_median": float(np.median(tok)) if tok else 0,
                                       "token_len_p95": float(np.quantile(tok, .95)) if tok else 0,
                                       "token_len_max": int(max(tok)) if tok else 0,
                                       "units_over_cap": sum(t > MAX_TOKENS for t in tok)}
    rt = sum(codec.decode(codec.encode(u["text"], 10 ** 6)) != u["text"] for u in dedup)
    meta = {"train_scans": len(train_scans), "heldout_dapt_scans": sorted(held), "n_heldout_dapt_scans": len(held),
            "mt5_dev_scan_overlap": len({u["scan"] for u in dedup} & dev_scans),
            "units_dropped_from_dev_scans": dropped_dev, "exact_duplicates_removed": len(units) - len(dedup),
            "dev_only_line_strings_checked": len(dev_only),
            "units_sharing_a_dev_only_line_string": shared,
            "of_which_string_absent_from_own_scan": shared_not_own,
            "units_with_words_not_in_own_scan": foreign,
            "codec_roundtrip_failures": rt, "layout_tokens": "removed; lines joined by a single space"}
    json.dump({"meta": meta, "units": dedup}, open(CORPUS, "w"), ensure_ascii=False)
    os.makedirs(DAPT_OUT, exist_ok=True)
    json.dump({"meta": meta, "stats": stats, "corpus": os.path.relpath(CORPUS, ROOT), "corpus_sha256": sha256_file(CORPUS)},
              open(os.path.join(DAPT_OUT, "corpus_v1.json"), "w"), indent=1)
    print(json.dumps(meta, indent=1)); print(json.dumps(stats, indent=1))


# ---------------------------------------------------------------- span corruption (T5 recipe)
def _sentinels(tok):
    s = {t.replace("▁", ""): i for t, i in tok.get_vocab().items() if "<extra_id_" in t}
    return [s[f"<extra_id_{k}>"] for k in range(100)]


def span_corrupt(ids, sent, rng, density=0.15, mean_span=3.0):
    n = len(ids)
    n_noise = max(1, int(round(n * density)))
    n_spans = max(1, int(round(n_noise / mean_span)))
    n_noise = min(n_noise, n - 1) if n > 1 else 1
    n_spans = min(n_spans, n_noise, max(1, n - n_noise))

    def split(total, parts):                                     # random composition of total into parts >= 1
        cuts = sorted(rng.sample(range(1, total), parts - 1)) if parts > 1 else []
        return [b - a for a, b in zip([0] + cuts, cuts + [total])]
    noise_l = split(n_noise, n_spans)
    keep_l = split(n - n_noise, n_spans) if n - n_noise >= n_spans else [n - n_noise] + [0] * (n_spans - 1)
    inp, tgt, pos = [], [], 0
    for k, (kl, nl) in enumerate(zip(keep_l, noise_l)):
        inp += ids[pos:pos + kl]; pos += kl
        inp.append(sent[k]); tgt += [sent[k]] + ids[pos:pos + nl]; pos += nl
    inp += ids[pos:]
    tgt.append(sent[min(n_spans, 99)])
    return inp, tgt


def _chunks(codec, text):
    ids = codec.encode(text, 10 ** 6)[:-1]                       # drop EOS; re-added after corruption
    return [ids[k:k + MAX_TOKENS] for k in range(0, len(ids), MAX_TOKENS)] or [[]]


def _batches(seqs, codec, sent, rng, token_budget, shuffle=True):
    eos, pad = codec.tok.eos_token_id, codec.tok.pad_token_id
    order = list(range(len(seqs)))
    if shuffle:
        rng.shuffle(order)
    batch, ntok = [], 0
    for i in order:
        if not seqs[i]:
            continue
        x, y = span_corrupt(seqs[i], sent, rng)
        batch.append((x + [eos], y + [eos])); ntok += len(x) + len(y)
        if ntok >= token_budget:
            yield _collate(batch, pad); batch, ntok = [], 0
    if batch:
        yield _collate(batch, pad)


def _collate(batch, pad):
    ls, lt = max(len(x) for x, _ in batch), max(len(y) for _, y in batch)
    return {"input_ids": torch.tensor([x + [pad] * (ls - len(x)) for x, _ in batch]),
            "attention_mask": torch.tensor([[1] * len(x) + [0] * (ls - len(x)) for x, _ in batch]),
            "labels": torch.tensor([y + [-100] * (lt - len(y)) for _, y in batch])}


def _units(part):
    return [u for u in json.load(open(CORPUS))["units"] if u["part"] == part]


@torch.no_grad()
def heldout_metrics(model, codec, sent, seed=0):
    """Fixed corruption of the DAPT-heldout units (seeded): denoising loss and reconstruction accuracies."""
    model.eval()
    dev = next(model.parameters()).device
    tok = codec.tok
    rng = random.Random(seed)
    seqs = [c for u in _units("heldout") for c in _chunks(codec, u["text"])]
    pieces = tok.convert_ids_to_tokens(list(range(len(tok))))
    clsf = {"historic/diacritic": lambda p: bool(re.search(r"[ūÿȳ¬ſäöüÄÖǕ̈]", p)),
            "punctuation": lambda p: bool(re.search(r"[.,:;()/\-]", p)),
            "capitalised": lambda p: bool(re.match(r"▁?[A-ZÄÖÜ]", p)), "digit": lambda p: bool(re.search(r"\d", p))}
    loss_sum = n_tok = ok = 0
    by = {k: [0, 0] for k in clsf}
    sset = set(sent)
    for b in _batches(seqs, codec, sent, rng, 1024, shuffle=False):          # small batches: 250k-vocabulary logits
        b = {k: v.to(dev) for k, v in b.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(**b)
        logits = out.logits.float(); lab = b["labels"]; valid = lab != -100
        ce = torch.nn.functional.cross_entropy(logits.transpose(1, 2), lab.clamp_min(0), reduction="none")
        loss_sum += float((ce * valid).sum()); n_tok += int(valid.sum())
        am = logits.argmax(-1)
        hit = (am == lab) & valid
        ok += int(hit.sum())
        for y_row, h_row in zip(lab.tolist(), hit.tolist()):
            for y, h in zip(y_row, h_row):
                if y < 0 or y in sset or y == tok.eos_token_id:
                    continue
                p = pieces[y] if y < len(pieces) else ""
                for k, f in clsf.items():
                    if f(p):
                        by[k][0] += 1; by[k][1] += h
    return {"heldout_units": len(seqs), "heldout_target_tokens": n_tok, "denoising_loss": loss_sum / max(1, n_tok),
            "pseudo_perplexity": math.exp(loss_sum / max(1, n_tok)), "token_reconstruction_accuracy": ok / max(1, n_tok),
            "accuracy_by_class": {k: {"tokens": v[0], "accuracy": v[1] / max(1, v[0])} for k, v in by.items()}}


def cmd_train(a):
    random.seed(a.seed), np.random.seed(a.seed), torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    codec, model = _load(BASE, dev)
    sent = _sentinels(codec.tok)
    seqs = [c for u in _units("train") for c in _chunks(codec, u["text"])]
    corpus_tokens = sum(map(len, seqs))
    rng = random.Random(a.seed)
    probe = list(_batches(seqs, codec, sent, random.Random(123), a.batch_tokens))
    steps_per_pass = len(probe)
    total = math.ceil(a.passes * steps_per_pass)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / total))
    ck_dir = os.path.join(CK, "dapt", a.name)
    os.makedirs(ck_dir, exist_ok=True)
    log = [{"step": 0, "tokens_seen": 0, **heldout_metrics(model, codec, sent)}]
    print(json.dumps({k: v for k, v in log[-1].items() if k != "accuracy_by_class"}), flush=True)
    step, tokens_seen, t0, p = 0, 0, time.time(), 0
    eval_at = set(int(round(total * f)) for f in (0.25, 0.5, 0.75, 1.0))
    while step < total:
        p += 1
        model.train()
        for b in _batches(seqs, codec, sent, rng, a.batch_tokens):
            b = {k: v.to(dev) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**b).loss
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            step += 1; tokens_seen += int(b["attention_mask"].sum()) + int((b["labels"] != -100).sum())
            if step in eval_at:
                e = {"step": step, "pass": p, "passes": step / steps_per_pass, "tokens_seen": tokens_seen,
                     "train_loss": float(loss), **heldout_metrics(model, codec, sent), "wall_s": time.time() - t0}
                log.append(e); print(json.dumps({k: v for k, v in e.items() if k != "accuracy_by_class"}), flush=True)
                model.train()
            if step >= total:
                break
    model.save_pretrained(os.path.join(ck_dir, "final")); codec.tok.save_pretrained(os.path.join(ck_dir, "final"))
    os.makedirs(DAPT_OUT, exist_ok=True)
    json.dump({"name": a.name, "classification": "DAPT-R1 RECONSTRUCTED_WITH_ASSUMPTION", "args": vars(a),
               "objective": "T5 span corruption, noise density 0.15, mean span 3, mT5 sentinels",
               "corpus": json.load(open(os.path.join(DAPT_OUT, "corpus_v1.json")))["corpus_sha256"],
               "train_units_chunks": len(seqs), "corpus_tokens": corpus_tokens, "steps_per_pass": steps_per_pass,
               "optimizer_steps": step, "log": log}, open(os.path.join(DAPT_OUT, f"train_{a.name}.json"), "w"), indent=1)


def cmd_eval(a):
    dev = torch.device("cuda")
    codec, model = _load(a.ckpt, dev)
    r = {"ckpt": a.ckpt, **heldout_metrics(model, codec, _sentinels(codec.tok))}
    os.makedirs(DAPT_OUT, exist_ok=True)
    json.dump(r, open(os.path.join(DAPT_OUT, f"eval_{a.tag}.json"), "w"), indent=1)
    print(json.dumps(r, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["corpus", "train", "eval"])
    ap.add_argument("--name", default="DAPT1")
    ap.add_argument("--passes", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-tokens", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", default=BASE)
    ap.add_argument("--tag", default="vanilla")
    a = ap.parse_args()
    {"corpus": cmd_corpus, "train": cmd_train, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
