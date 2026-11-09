"""mT5 line-level correction trained on out-of-fold OCR pairs.

Reuses the Codec / batching / generation of hand_paper_v1/postprocess/mt5.py.

  pairs   out-of-fold OCR -> GT pairs: the fold-A recognizer transcribes fold-B TRAIN lines and vice versa
          (experiments/mt5_recovery/splits/line_oof_folds.json); greedy decoding, line-length cap
  train   mt5-small, CE only, AdamW lr 2e-5 linear decay (PAPER), weight decay 0.01, batch 64, early stopping on the
          internal mT5-dev CER (10 % of the scans of each fold, scan-disjoint from mT5-train)
  eval    correction metrics and safety metrics on mT5-dev (or another pair file)

Pairs, predictions and weights live in git-ignored outputs/mt5_recovery/ (READ text is never tracked); summaries in
experiments/mt5_recovery/. Never touches the READ test split; official validation is not used.

    python -m hand_paper_v1.postprocess.mt5_recovery pairs --name oofc
    python -m hand_paper_v1.postprocess.mt5_recovery train --pairs oofc --name L0A_s0
    python -m hand_paper_v1.postprocess.mt5_recovery eval  --pairs oofc --name L0A_s0
"""
import argparse
import json
import math
import os
import random
import time

import Levenshtein
import numpy as np
import torch

from hand_paper_v1.training.provenance import ROOT, sha256_file

OUT = os.path.join(ROOT, "experiments", "mt5_recovery")                 # tracked: summaries only
CK = os.path.join(ROOT, "outputs", "mt5_recovery")                       # git-ignored: pairs, predictions, weights
FOLDS = os.path.join(OUT, "splits", "line_oof_folds.json")
OOF_CKPT = {"A": "outputs/arxiv_v1_reconstruction/line_oofc_A/line_best.pt",   # selected on oof_A_dev
            "B": "outputs/arxiv_v1_reconstruction/line_oofc_B/line_best.pt"}   # selected on oof_B_dev
BASE = "google/mt5-small"
EQ52 = {"alpha": 0.6, "beta": 0.3, "gamma": 0.1}   # v1 Eq. com_loss: 0.6 L_CE + 0.3 L_sim + 0.1 L_layout (PAPER_EXPLICIT)


# ---------------------------------------------------------------- pairs (out-of-fold)
def cmd_pairs(a):
    from hand_paper_v1.analysis.line_ensemble import ensemble_decode, set_line_cap
    from hand_paper_v1.config import load_config
    from hand_paper_v1.datasets.read2016 import READ2016Level, collate, load_charset, set_canvas
    from hand_paper_v1.models.hand import HANDModel
    cs, dev = load_charset(), torch.device("cuda")
    cfg, _ = load_config()
    rows, meta = [], {"source": "M0 out-of-fold", "folds": FOLDS, "recognizers": {}}
    for model_fold, target_fold in (("A", "B"), ("B", "A")):
        p = os.path.join(ROOT, OOF_CKPT[model_fold])
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m = HANDModel(ck["config"], len(cs)).to(dev); m.load_state_dict(ck["model"]); m.eval()
        set_canvas(ck["config"])
        set_line_cap(0.95, 15)                                           # line-length cap, as in the line recognizer
        meta["recognizers"][model_fold] = {"path": OOF_CKPT[model_fold], "sha256": sha256_file(p), "step": ck.get("step"),
                                           "transcribes_fold": target_fold}
        ds = READ2016Level("line", f"oof_{target_fold}", ck["config"], cs)
        dl = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False, num_workers=6, collate_fn=lambda b: collate(b, len(cs)))
        k = 0
        for b in dl:
            ids = ensemble_decode([m], [b["images"].to(dev)], b["image_hw"], "line")
            for t, g in zip(ids, b["texts"]):
                it = ds.items[k]; k += 1
                src = "".join(cs[i] for i in t)
                rows.append({"sample_id": it["name"], "name": it["name"], "scan": os.path.basename(it["scan_path"]),
                             "fold": target_fold, "source_fold": target_fold, "recogniser_fold": model_fold,
                             "recogniser_sha256": meta["recognizers"][model_fold]["sha256"], "src": src, "tgt": g,
                             "edits": Levenshtein.distance(src, g)})
        del m
        torch.cuda.empty_cache()
    os.makedirs(CK, exist_ok=True)
    pp = os.path.join(CK, f"pairs_{a.name}.json")
    json.dump({"meta": meta, "rows": rows}, open(pp, "w"), ensure_ascii=False)
    # integrity: every OOF line exactly once, transcribed by the other fold's recognizer
    from hand_paper_v1.config import load_config as _lc
    from hand_paper_v1.datasets.read2016 import READ2016Level as _L
    expected = {it["name"] for f in ("A", "B") for it in _L("line", f"oof_{f}", _lc()[0], cs).items}
    ids = [r["sample_id"] for r in rows]
    integrity = {"lines": len(rows), "expected": len(expected), "missing": len(expected - set(ids)),
                 "duplicates": len(ids) - len(set(ids)), "unexpected": len(set(ids) - expected),
                 "cross_fold_leakage": sum(r["source_fold"] == r["recogniser_fold"] for r in rows)}
    tr, dv, dev_scans = split_rows(rows)
    full = lambda rr: error_profile(rr)
    agg = lambda rr: {k: v for k, v in error_profile(rr).items() if not k.startswith("top_") and k != "errors_by_class"}
    prof = {"joint": agg(rows), "fold_A_targets (R_B)": agg([r for r in rows if r["fold"] == "A"]),
            "fold_B_targets (R_A)": agg([r for r in rows if r["fold"] == "B"]),
            "mt5_train (error channel)": full(tr), "mt5_dev (aggregate only)": agg(dv)}
    os.makedirs(OUT, exist_ok=True)
    json.dump({"meta": meta, "pair_corpus": os.path.relpath(pp, ROOT), "pair_corpus_sha256": sha256_file(pp),
               "integrity": integrity, "n_train_pairs": len(tr), "n_dev_pairs": len(dv), "error_profile": prof},
              open(os.path.join(OUT, f"pairs_{a.name}.json"), "w"), indent=1, ensure_ascii=False)
    print("integrity", json.dumps(integrity))
    for k, v in prof.items():
        print(k, json.dumps({q: x for q, x in v.items() if not isinstance(x, (list, dict))}), flush=True)


DIACRITIC = set("äöüÄÖÜūŪv̈ẅÿëïāēīōȳ\u0304\u0308")
HISTORIC = set("ſßꝛ¬ūv̈ÿ⁊")


def _cls(c):
    if c == " ":
        return "space"
    if c in DIACRITIC or not c.isascii() and c.isalpha():
        return "diacritic/historic letter"
    if c.isalpha():
        return "letter"
    if c.isdigit():
        return "digit"
    return "punctuation/mark"


def error_profile(rows):
    """Empirical OCR error channel of (src = OCR, tgt = GT) pairs."""
    from hand_paper_v1.metrics.text import text_metrics
    S = D = I = sp_ins = sp_del = case = 0
    conf, dels, inss, by_cls = {}, {}, {}, {}
    for r in rows:
        for op, i, j in Levenshtein.editops(r["src"], r["tgt"]):    # src -> tgt: what the OCR got wrong
            if op == "replace":
                g, o = r["tgt"][j], r["src"][i]
                S += 1; k = f"{g}->{o}"; conf[k] = conf.get(k, 0) + 1
                case += g.lower() == o.lower()
                c = "case" if g.lower() == o.lower() else _cls(g)
            elif op == "delete":                                   # extra OCR char
                o = r["src"][i]; I += 1; sp_ins += o == " "; inss[o] = inss.get(o, 0) + 1; c = "insert " + _cls(o)
            else:                                                  # missing OCR char
                g = r["tgt"][j]; D += 1; sp_del += g == " "; dels[g] = dels.get(g, 0) + 1; c = "delete " + _cls(g)
            by_cls[c] = by_cls.get(c, 0) + 1
    src, tgt = [r["src"] for r in rows], [r["tgt"] for r in rows]
    m = text_metrics(src, tgt)
    words = sum(len(t.split()) for t in tgt)
    wexact = 0
    for sr, t in zip(src, tgt):
        wexact += sum(op == "equal" and (i2 - i1) for op, i1, i2, _, _ in Levenshtein.opcodes(sr.split(), t.split()))
    bylen = {}
    for lo, hi in ((0, 10), (10, 20), (20, 30), (30, 40), (40, 999)):
        sel = [k for k, t in enumerate(tgt) if lo <= len(t) < hi]
        if sel:
            bylen[f"{lo}-{hi}"] = {"n": len(sel), "cer": sum(Levenshtein.distance(src[k], tgt[k]) for k in sel)
                                   / max(1, sum(len(tgt[k]) for k in sel))}
    byscan = {}
    for r in rows:
        e = byscan.setdefault(r["scan"], [0, 0])
        e[0] += Levenshtein.distance(r["src"], r["tgt"]); e[1] += len(r["tgt"])
    sc = np.array([e[0] / max(1, e[1]) for e in byscan.values()])
    top = lambda d: sorted(d.items(), key=lambda x: -x[1])[:25]
    return {"lines": len(rows), "chars": sum(map(len, tgt)), "words": words, "cer": m["cer_dan"], "wer": m["wer_dan"],
            "S": S, "D": D, "I": I, "exact_line_accuracy": sum(a_ == b_ for a_, b_ in zip(src, tgt)) / max(1, len(rows)),
            "exact_word_accuracy": wexact / max(1, words), "space_inserted": sp_ins, "space_deleted": sp_del,
            "case_substitutions": case, "errors_by_class": dict(sorted(by_cls.items(), key=lambda x: -x[1])),
            "cer_by_line_length": bylen,
            "cer_by_scan": {"scans": len(sc), "median": float(np.median(sc)), "p90": float(np.quantile(sc, .9)),
                            "max": float(sc.max()), "min": float(sc.min())},
            "top_substitutions_gt_to_ocr": top(conf), "top_deleted_gt_chars": top(dels), "top_inserted_ocr_chars": top(inss)}


def split_rows(rows, seed=None):
    """mT5 train / dev by source scan, from the fixed scan manifests (splits/mt5_*_scans.json)."""
    d = os.path.join(OUT, "splits")
    dev = set(json.load(open(os.path.join(d, "mt5_dev_scans.json")))["scans"])
    train = set(json.load(open(os.path.join(d, "mt5_train_scans.json")))["scans"])
    assert not dev & train and all(r["scan"] in dev | train for r in rows)
    return [r for r in rows if r["scan"] in train], [r for r in rows if r["scan"] in dev], sorted(dev)


# ---------------------------------------------------------------- safety metrics
def correction_metrics(src, out, ref):
    from hand_paper_v1.metrics.text import text_metrics
    mi, mo = text_metrics(src, ref), text_metrics(out, ref)
    imp = unch = wors = changed_correct = 0
    fixed = new_err = mods = corrupted_chars = correct_chars = 0
    words_fixed = words_corrupted = 0
    len_change = []
    for s, o, g in zip(src, out, ref):
        es, eo = Levenshtein.distance(s, g), Levenshtein.distance(o, g)
        imp += eo < es; wors += eo > es; unch += eo == es
        changed_correct += (s == g and o != g)
        fixed += max(0, es - eo); new_err += max(0, eo - es)
        mods += Levenshtein.distance(s, o)
        len_change.append(len(o) - len(s))
        ok = set()                                                  # src positions that are correct w.r.t. the reference
        for tag, i1, i2, j1, j2 in Levenshtein.opcodes(s, g):
            if tag == "equal":
                ok |= set(range(i1, i2))
        touched = set()
        for tag, i1, i2, j1, j2 in Levenshtein.opcodes(s, o):
            if tag != "equal":
                touched |= set(range(i1, max(i2, i1 + 1)))
        correct_chars += len(ok); corrupted_chars += len(ok & touched)
        ws, wo, wg = s.split(), o.split(), g.split()
        okw = {i for tag, i1, i2, j1, j2 in Levenshtein.opcodes(ws, wg) if tag == "equal" for i in range(i1, i2)}
        tw = set()
        for tag, i1, i2, j1, j2 in Levenshtein.opcodes(ws, wo):
            if tag != "equal":
                tw |= set(range(i1, max(i2, i1 + 1)))
        words_corrupted += len(okw & tw)
        badw = set(range(len(ws))) - okw                            # wrong source words that the output makes right
        okw_out = {j for tag, i1, i2, j1, j2 in Levenshtein.opcodes(wo, wg) if tag == "equal" for j in range(i1, i2)}
        words_fixed += max(0, len(okw_out) - len(okw)) if badw else 0
    n = len(src)
    es_tot = sum(Levenshtein.distance(s, g) for s, g in zip(src, ref))
    perfect = [(s, o) for s, o, g in zip(src, out, ref) if s == g]
    wrong = [(Levenshtein.distance(s, g), Levenshtein.distance(o, g)) for s, o, g in zip(src, out, ref) if s != g]
    ratio = np.array([len(o) / max(1, len(s)) for s, o in zip(src, out)])
    harmful = new_err
    neutral = max(0, mods - fixed - harmful)
    extra = {"perfect_inputs": len(perfect), "perfect_inputs_unchanged": sum(s == o for s, o in perfect),
             "perfect_inputs_damaged": sum(s != o for s, o in perfect),
             "incorrect_inputs": len(wrong), "incorrect_fully_corrected": sum(eo == 0 for es, eo in wrong),
             "incorrect_partially_corrected": sum(0 < eo < es for es, eo in wrong),
             "incorrect_unchanged_distance": sum(eo == es for es, eo in wrong),
             "incorrect_worsened": sum(eo > es for es, eo in wrong),
             "edits_useful": fixed, "edits_harmful": harmful, "edits_neutral": neutral,
             "modification_rate_lines": sum(s != o for s, o in zip(src, out)) / max(1, n),
             "false_correction_rate": sum(s != o for s, o in perfect) / max(1, len(perfect)),
             "length_ratio_mean": float(ratio.mean()) if n else 1.0, "length_ratio_p95": float(np.quantile(ratio, .95)) if n else 1.0,
             "length_ratio_max": float(ratio.max()) if n else 1.0, "runaway_outputs": int((ratio > 1.5).sum()),
             "empty_outputs": sum(not o.strip() for o in out)}
    return {**extra, "input_cer": mi["cer_dan"], "input_wer": mi["wer_dan"], "output_cer": mo["cer_dan"], "output_wer": mo["wer_dan"],
            "net_cer_gain_pp": (mi["cer_dan"] - mo["cer_dan"]) * 100, "net_wer_gain_pp": (mi["wer_dan"] - mo["wer_dan"]) * 100,
            "samples": n, "improved": imp, "unchanged": unch, "worsened": wors,
            "correct_samples_changed": changed_correct, "correct_samples": sum(s == g for s, g in zip(src, ref)),
            "errors_fixed_chars": fixed, "new_errors_chars": new_err, "modifications_chars": mods,
            "correct_chars_corrupted": corrupted_chars, "correct_chars": correct_chars,
            "words_fixed": words_fixed, "correct_words_corrupted": words_corrupted,
            "correction_precision": fixed / max(1, mods), "correction_recall": fixed / max(1, es_tot),
            "hallucination_rate": sum(abs(l) > 5 for l in len_change) / max(1, n),
            "mean_length_change": float(np.mean(len_change)) if len_change else 0.0,
            "char_preservation_rate": 1 - corrupted_chars / max(1, correct_chars),
            "layout_violations": sum(any(c in o for c in "ⓟⓝⓢⓐⓑⓅⓃⓈⒶⒷ\n") for o in out)}


# ---------------------------------------------------------------- train / eval
def _load(path, dev):
    from hand_paper_v1.datasets.read2016 import load_charset
    from hand_paper_v1.postprocess.mt5 import _load_tok_model
    return _load_tok_model(path, load_charset(), dev)


_SENT = {}


def SENTINEL_IDS(tok):
    """mT5 span-corruption sentinels, from the vocabulary ('▁<extra_id_N>' pieces in transformers 5.12.1)."""
    if not _SENT:
        _SENT["ids"] = {i for t, i in tok.get_vocab().items() if "<extra_id_" in t}
    return _SENT["ids"]


@torch.no_grad()
def _generate_ids(model, codec, texts, max_len, bs=128):
    dev = next(model.parameters()).device
    pad, out = codec.tok.pad_token_id, []
    for k in range(0, len(texts), bs):
        enc = [codec.encode(s, max_len) for s in texts[k:k + bs]]
        L = max(map(len, enc))
        ids = torch.tensor([e + [pad] * (L - len(e)) for e in enc], device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            g = model.generate(input_ids=ids, attention_mask=(ids != pad).long(), max_new_tokens=max_len, num_beams=1,
                               do_sample=False)
        out += g.tolist()
    return out


NBEST_SEP = " ◆ "                                    # N-best input separator (reserved, NFKC-stable, not in the READ charset)


def with_nbest(rows):
    """N-best mode: model input = OCR top-1 + recognizer beam alternatives (nbest_oofc.json); metrics keep the OCR top-1."""
    nb = json.load(open(os.path.join(CK, "nbest_oofc.json")))["nbest"]
    return [dict(r, src_top1=r["src"], src=NBEST_SEP.join(nb[r["sample_id"]])) for r in rows]


def cmd_train(a):
    from hand_paper_v1.metrics.text import text_metrics
    from hand_paper_v1.postprocess.mt5 import _batches, correct_texts, eq52_loss
    random.seed(a.seed), np.random.seed(a.seed), torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    codec, model = _load(a.init, dev)                      # BASE, or a domain-adapted checkpoint
    rows = json.load(open(os.path.join(CK, f"pairs_{a.pairs}.json")))["rows"]
    tr, dv, dev_scans = split_rows(rows)
    n_real = len(tr)
    if a.mix == "p0":                                   # natural error oversampling: + n_real draws from erroneous real pairs
        err = [r for r in tr if r["src"] != r["tgt"]]
        tr = tr + random.Random("mix-p0-0").choices(err, k=n_real)
    elif a.mix in ("p1", "p2"):                         # real OOF + controlled synthetic perturbations (mT5-train GT only)
        syn = json.load(open(os.path.join(CK, "pairs_perturbed_v1.json")))["rows"]
        keep = {0} if a.mix == "p1" else {0, 1}
        syn = [r for r in syn if r["variant"] in keep]
        assert {r["scan"] for r in syn} <= set(json.load(open(os.path.join(OUT, "splits", "mt5_train_scans.json")))["scans"])
        tr = tr + syn
    for r in rows:
        assert codec.decode(codec.encode(r["tgt"], 10 ** 6)) == " ".join(r["tgt"].split()), r["tgt"]
    w = [1.0, 0.0, 0.0] if a.loss == "ce" else [EQ52["alpha"], EQ52["beta"], EQ52["gamma"]]
    layout_ids = torch.tensor([-1], device=dev)
    steps_per_epoch = math.ceil(len(tr) / a.batch)
    stages = ([(1, a.stage1_lr, a.stage1_epochs)] if a.stage1_epochs else []) + [(2, a.lr, a.epochs)]
    ck_dir = os.path.join(CK, a.name)
    os.makedirs(ck_dir, exist_ok=True)
    if a.input_mode == "nbest":
        assert a.mix == "none"
        tr, dv = with_nbest(tr), with_nbest(dv)
    dsrc, dtgt = [r["src"] for r in dv], [r["tgt"] for r in dv]          # model input
    dtop1 = [r.get("src_top1", r["src"]) for r in dv]                      # OCR top-1: copy baseline / metrics
    base = text_metrics(dtop1, dtgt)
    log = [{"epoch": 0, "dev_cer_uncorrected": base["cer_dan"], "dev_wer_uncorrected": base["wer_dan"]}]
    print(json.dumps(log[-1]), flush=True)
    best, t0, step, ep = None, time.time(), 0, 0
    for stage, lr, n_ep in stages:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=a.weight_decay)
        total = steps_per_epoch * n_ep
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s, total=total: max(0.0, 1 - s / total))
        since = 0
        rng = random.Random(a.seed + stage)
        for _ in range(n_ep):
            ep += 1
            model.train()
            agg = []
            for b, _ in _batches(tr, codec, a.batch, a.max_len, rng, 0.0, True):
                b = {k: v.to(dev) for k, v in b.items()}
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, parts = eq52_loss(model, b, layout_ids, w)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(), sched.step()
                agg.append(parts); step += 1
            pred = correct_texts(model, codec, dsrc, 128, a.max_len, 1)
            m = text_metrics(pred, dtgt)
            model.eval()
            with torch.no_grad():                                   # teacher-forced dev CE, token / EOS accuracy
                dce, tok_ok, tok_n, eos_ok, first_ok = [], 0, 0, 0, 0
                for b, _ in _batches(dv, codec, a.batch, a.max_len, random.Random(0), 0.0, False):
                    b = {k: v.to(dev) for k, v in b.items()}
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        dce.append(eq52_loss(model, b, layout_ids, [1.0, 0.0, 0.0])[1]["ce"])
                        am = model(**b).logits.argmax(-1)
                    lab = b["labels"]; valid = lab != -100
                    tok_ok += int(((am == lab) & valid).sum()); tok_n += int(valid.sum())
                    first_ok += int((am[:, 0] == lab[:, 0]).sum())
                    last = valid.sum(1) - 1
                    eos_ok += int((am[torch.arange(len(last)), last] == codec.tok.eos_token_id).sum())
                gen_ids = _generate_ids(model, codec, dsrc, a.max_len)
            cm = correction_metrics(dtop1, pred, dtgt)
            e = {"epoch": ep, "stage": stage, "step": step, "lr": sched.get_last_lr()[0], "dev_cer": m["cer_dan"],
                 "dev_wer": m["wer_dan"], "dev_ce": float(np.mean(dce)),
                 **{f"train_{k}": float(np.mean([p[k] for p in agg])) for k in agg[0]},
                 "copy_rate": 1 - cm["modification_rate_lines"], "improved": cm["improved"], "worsened": cm["worsened"],
                 "perfect_inputs_damaged": cm["perfect_inputs_damaged"], "edits_harmful": cm["edits_harmful"],
                 "length_ratio_mean": cm["length_ratio_mean"], "empty_outputs": cm["empty_outputs"],
                 "runaway_outputs": cm["runaway_outputs"], "tf_token_accuracy": tok_ok / max(1, tok_n),
                 "tf_eos_accuracy": eos_ok / max(1, len(dv)), "tf_first_token_accuracy": first_ok / max(1, len(dv)),
                 "sentinel_first_rate": float(np.mean([len(g) > 1 and g[1] in SENTINEL_IDS(codec.tok) for g in gen_ids])),
                 "eos_termination_rate": float(np.mean([codec.tok.eos_token_id in g[1:] for g in gen_ids])),
                 "wall_s": time.time() - t0}
            log.append(e)
            print(json.dumps(e), flush=True)
            # selection: dev CER; within 0.02 pp of the best, the checkpoint with fewer harmful edits
            better = best is None or m["cer_dan"] < best["dev_cer"] - 2e-4 or (
                abs(m["cer_dan"] - best["dev_cer"]) <= 2e-4 and e["edits_harmful"] < best["edits_harmful"])
            if a.save_every_epoch:
                model.save_pretrained(os.path.join(ck_dir, f"epoch_{ep:02d}"))
                codec.tok.save_pretrained(os.path.join(ck_dir, f"epoch_{ep:02d}"))
            if better:
                best, since = e, 0
                model.save_pretrained(os.path.join(ck_dir, "best")); codec.tok.save_pretrained(os.path.join(ck_dir, "best"))
            else:
                since += 1
                if stage == 2 and a.patience and since >= a.patience and ep >= a.min_epochs:
                    break
    os.makedirs(OUT, exist_ok=True)
    json.dump({"name": a.name, "pairs": a.pairs, "args": vars(a), "base_model": a.init, "loss_weights": w,
               "mix": a.mix, "n_real_train_pairs": n_real, "n_train_pairs": len(tr), "n_dev_pairs": len(dv), "dev_scans": dev_scans,
               "params": sum(p.numel() for p in model.parameters()), "best": best, "log": log},
              open(os.path.join(OUT, f"train_{a.name}.json"), "w"), indent=1)


def cmd_eval(a):
    from hand_paper_v1.postprocess.mt5 import correct_texts
    dev = torch.device("cuda")
    rows = json.load(open(os.path.join(CK, f"pairs_{a.pairs}.json")))["rows"]
    _, dv, _ = split_rows(rows)
    codec, model = _load(os.path.join(CK, a.name, "best"), dev)
    if a.input_mode == "nbest":
        dv = with_nbest(dv)
    inp, ref = [r["src"] for r in dv], [r["tgt"] for r in dv]
    src = [r.get("src_top1", r["src"]) for r in dv]
    out = correct_texts(model, codec, inp, 128, a.max_len, a.beams)
    json.dump({"src": src, "out": out, "ref": ref}, open(os.path.join(CK, a.name, f"dev_outputs_b{a.beams}.json"), "w"),
              ensure_ascii=False)
    res = {"name": a.name, "pairs": a.pairs, "beams": a.beams, **correction_metrics(src, out, ref),
           "copy_baseline": correction_metrics(src, src, ref)}
    json.dump(res, open(os.path.join(OUT, f"eval_{a.name}_b{a.beams}.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pairs", "train", "eval"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--pairs", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--loss", default="ce", choices=["ce", "eq52"])
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--stage1-lr", type=float, default=3e-4)
    ap.add_argument("--stage1-epochs", type=int, default=0, help="D-022 staged fallback (0 = paper lr only)")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--patience", type=int, default=5, help="0 = no early stopping (full schedule)")
    ap.add_argument("--min-epochs", type=int, default=0, help="patience cannot stop training before this epoch")
    ap.add_argument("--save-every-epoch", action="store_true")
    ap.add_argument("--input-mode", default="top1", choices=["top1", "nbest"], help="nbest = MT5-T2 (OCR beam alternatives)")
    ap.add_argument("--init", default=BASE, help="initial checkpoint (default google/mt5-small)")
    ap.add_argument("--mix", default="none", choices=["none", "p0", "p1", "p2"],
                    help="p0 natural error oversampling (50 % extra erroneous real); p1 real + synthetic v1 variant 0 (50/50); "
                         "p2 real + variants 0-1 (33/67)")
    ap.add_argument("--beams", type=int, default=1)
    a = ap.parse_args()
    {"pairs": cmd_pairs, "train": cmd_train, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
