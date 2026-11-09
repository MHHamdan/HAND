"""mT5 generation-pipeline diagnostics. Pipeline diagnostics only; no training.

  tokens   target tokenisation / label audit on mT5-train + mT5-dev pairs, special-token ids (tokenizer vs model config vs
           generation config), effective generation configuration
  tf       teacher-forced diagnostics of a checkpoint on mT5-dev: token / first-token / EOS accuracy, EOS probability at the
           correct end, sentinel probability at position 1, accuracy by position, teacher-forced argmax CER; free-generation
           first-divergence audit; sentinel-first rate, EOS termination

    python -m hand_paper_v1.postprocess.mt5_diag tokens
    python -m hand_paper_v1.postprocess.mt5_diag tf --ckpt google/mt5-small --tag base
"""
import argparse
import json
import os

import numpy as np
import torch

from hand_paper_v1.postprocess.mt5_recovery import BASE, CK, OUT, _load, split_rows

DIAG = os.path.join(OUT, "diagnostics")


def _rows():
    rows = json.load(open(os.path.join(CK, "pairs_oofc.json")))["rows"]
    return split_rows(rows)


def _sentinels(tok):
    """Sentinel ids from the vocabulary itself (transformers 5.12.1 stores them as '▁<extra_id_N>' pieces, ids 250000-250099;
    tok.convert_tokens_to_ids('<extra_id_0>') returns the unk id there, so it must not be used)."""
    return {t.replace("▁", ""): i for t, i in tok.get_vocab().items() if "<extra_id_" in t}


def cmd_tokens(a):
    from hand_paper_v1.postprocess.mt5 import _batches
    import random
    dev = torch.device("cpu")
    codec, model = _load(BASE, dev)
    tok = codec.tok
    tr, dv, _ = _rows()
    sent = _sentinels(tok)
    sent_ids = set(sent.values())
    eos, pad = tok.eos_token_id, tok.pad_token_id
    res = {"pairs_checked": {"mt5_train": len(tr), "mt5_dev": len(dv)}}
    for name, rows in (("mt5_train", tr), ("mt5_dev", dv)):
        miss = dup = notlast = sent_in = rt = sent_first = 0
        for r in rows:
            ids = codec.encode(r["tgt"], a.max_len)
            miss += ids.count(eos) == 0; dup += ids.count(eos) > 1; notlast += bool(ids) and ids[-1] != eos
            sent_in += any(i in sent_ids for i in ids); sent_first += bool(ids) and ids[0] in sent_ids
            rt += codec.decode(ids) != " ".join(r["tgt"].split())
        # labels exactly as training builds them (same _batches)
        masked_eos = nonpad_masked = pad_unmasked = 0
        for b, chunk in _batches(rows, codec, 64, a.max_len, random.Random(0), 0.0, False):
            lab = b["labels"]
            for k, r in enumerate(chunk):
                ids = codec.encode(r["tgt"], a.max_len)
                row = lab[k].tolist()
                masked_eos += row[len(ids) - 1] != eos
                nonpad_masked += any(x == -100 for x in row[:len(ids)])
                pad_unmasked += any(x != -100 for x in row[len(ids):])
        unk_t = sum(codec.encode(r["tgt"], a.max_len).count(tok.unk_token_id) for r in rows)
        res[name] = {"unk_tokens_in_targets": unk_t, "eos_missing": miss, "eos_duplicated": dup, "eos_not_last": notlast, "eos_masked_in_labels": masked_eos,
                     "non_padding_masked": nonpad_masked, "padding_not_masked": pad_unmasked,
                     "sentinel_in_targets": sent_in, "sentinel_first_target_token": sent_first, "round_trip_mismatches": rt}
    res["examples_ids_only"] = "not written: token ids / pieces of READ lines are READ text"
    cfg, gc = model.config, model.generation_config
    res["special_tokens"] = {
        "tokenizer": {"pad": pad, "eos": eos, "unk": tok.unk_token_id, "extra_id_0": sent.get("<extra_id_0>"),
                      "extra_id_range": [min(sent_ids), max(sent_ids)], "n_extra_ids": len(sent_ids),
                      "extra_ids_in_all_special_ids": len(sent_ids & set(tok.all_special_ids))},
        "model_config": {"pad": cfg.pad_token_id, "eos": cfg.eos_token_id, "decoder_start": cfg.decoder_start_token_id},
        "generation_config": {"pad": gc.pad_token_id, "eos": gc.eos_token_id, "decoder_start": gc.decoder_start_token_id}}
    eff = {k: getattr(gc, k, None) for k in ("decoder_start_token_id", "eos_token_id", "pad_token_id", "max_length",
                                             "max_new_tokens", "min_length", "min_new_tokens", "num_beams", "do_sample",
                                             "length_penalty", "early_stopping", "forced_eos_token_id", "bad_words_ids",
                                             "no_repeat_ngram_size", "repetition_penalty", "temperature", "top_k", "top_p")}
    eff["call_site_overrides (mt5.correct_texts)"] = {"max_new_tokens": a.max_len, "num_beams": 1, "do_sample": False}
    res["generation_config_effective"] = eff
    os.makedirs(DIAG, exist_ok=True)
    json.dump(res, open(os.path.join(DIAG, "tokens_audit.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "examples_ids_only"}, indent=1))


@torch.no_grad()
def cmd_tf(a):
    import Levenshtein
    from hand_paper_v1.metrics.text import text_metrics
    from hand_paper_v1.postprocess.mt5 import _batches
    import random
    dev = torch.device("cuda")
    codec, model = _load(a.ckpt, dev)
    model.eval()
    tok = codec.tok
    _, dv, _ = _rows()
    sent_ids = torch.tensor(sorted(_sentinels(tok).values()), device=dev)
    eos = tok.eos_token_id
    s0 = _sentinels(tok)["<extra_id_0>"]
    tot = cor = f_tot = f_cor = e_tot = e_cor = 0
    e_prob, s_prob1, s0_prob1, first_rank, s0_rank = [], [], [], [], []
    by_pos = {}
    tf_text = []
    for b, chunk in _batches(dv, codec, 64, a.max_len, random.Random(0), 0.0, False):
        b = {k: v.to(dev) for k, v in b.items()}
        logits = model(**b).logits.float()
        p = torch.softmax(logits, -1)
        lab = b["labels"]
        pred = logits.argmax(-1)
        for k in range(lab.shape[0]):
            L = int((lab[k] != -100).sum())
            y, yh = lab[k, :L], pred[k, :L]
            ok = (y == yh)
            tot += L; cor += int(ok.sum())
            f_tot += 1; f_cor += int(ok[0])
            e_tot += 1; e_cor += int(yh[L - 1] == eos)
            e_prob.append(float(p[k, L - 1, eos]))
            s_prob1.append(float(p[k, 0, sent_ids].sum())); s0_prob1.append(float(p[k, 0, s0]))
            first_rank.append(int((p[k, 0] > p[k, 0, y[0]]).sum()) + 1)
            s0_rank.append(int((p[k, 0] > p[k, 0, s0]).sum()) + 1)
            for t in range(L):
                q = by_pos.setdefault(min(t, 20), [0, 0]); q[0] += 1; q[1] += int(ok[t])
            ids = yh.tolist()
            ids = ids[:ids.index(eos)] if eos in ids else ids
            tf_text.append(codec.decode(ids))
    ref = [r["tgt"] for r in dv]
    res = {"ckpt": a.ckpt, "tag": a.tag, "dev_pairs": len(dv),
           "tf_token_accuracy": cor / tot, "tf_first_token_accuracy": f_cor / f_tot, "tf_eos_accuracy": e_cor / e_tot,
           "tf_eos_mean_prob_at_end": float(np.mean(e_prob)),
           "p_any_sentinel_pos1_mean": float(np.mean(s_prob1)), "p_extra_id_0_pos1_mean": float(np.mean(s0_prob1)),
           "extra_id_0_rank_pos1_median": float(np.median(s0_rank)),
           "correct_first_token_rank_median": float(np.median(first_rank)),
           "correct_first_token_rank1_share": float(np.mean(np.array(first_rank) == 1)),
           "tf_accuracy_by_position": {str(t): v[1] / v[0] for t, v in sorted(by_pos.items())},
           "tf_argmax_cer": text_metrics(tf_text, ref)["cer_dan"], "tf_argmax_wer": text_metrics(tf_text, ref)["wer_dan"]}
    # free generation first-divergence audit (first n dev lines, fixed order)
    sub = dv[:a.n_div]
    enc = [codec.encode(r["src"], a.max_len) for r in sub]
    pad = tok.pad_token_id
    gens = []
    for k in range(0, len(enc), 32):
        e = enc[k:k + 32]; Lm = max(map(len, e))
        ids = torch.tensor([x + [pad] * (Lm - len(x)) for x in e], device=dev)
        g = model.generate(input_ids=ids, attention_mask=(ids != pad).long(), max_new_tokens=a.max_len, num_beams=1,
                           do_sample=False)
        gens += [x.tolist() for x in g]
    div = {"diverges_at_token_1": 0, "diverges_tokens_2_5": 0, "diverges_later": 0, "never_diverges": 0,
           "never_emits_eos": 0, "sentinel_first_token": 0, "recovers_after_divergence": 0}
    examples = []
    sset = set(sent_ids.tolist())
    for r, g in zip(sub, gens):
        g = [t for t in g if t != pad] if g and g[0] == pad else g     # drop decoder start
        g = g[1:] if g and g[0] == model.config.decoder_start_token_id else g
        y = codec.encode(r["tgt"], a.max_len)
        div["never_emits_eos"] += eos not in g
        div["sentinel_first_token"] += bool(g) and g[0] in sset
        d = next((i for i, (u, v) in enumerate(zip(g, y)) if u != v), None)
        if d is None and len(g) == len(y):
            div["never_diverges"] += 1; continue
        d = d if d is not None else min(len(g), len(y))
        div["diverges_at_token_1" if d == 0 else "diverges_tokens_2_5" if d < 5 else "diverges_later"] += 1
        tail_g, tail_y = g[d + 1:], y[d + 1:]
        div["recovers_after_divergence"] += bool(tail_y) and tail_g[:len(tail_y)] == tail_y
        if len(examples) < 10:
            examples.append({"first_divergence": d, "generated_is_sentinel": d < len(g) and g[d] in sset,
                             "eos_emitted": eos in g, "gen_len": len(g), "gt_len": len(y)})   # no token strings (READ text)
    all_gen = []
    for k in range(0, len(dv), 64):
        e = [codec.encode(r["src"], a.max_len) for r in dv[k:k + 64]]; Lm = max(map(len, e))
        ids = torch.tensor([x + [pad] * (Lm - len(x)) for x in e], device=dev)
        all_gen += [x.tolist() for x in model.generate(input_ids=ids, attention_mask=(ids != pad).long(),
                                                       max_new_tokens=a.max_len, num_beams=1, do_sample=False)]
    starts = [g[1] if len(g) > 1 else None for g in all_gen]
    res["free_sentinel_first_rate"] = float(np.mean([s in sset for s in starts]))
    res["free_eos_termination_rate"] = float(np.mean([eos in g[1:] for g in all_gen]))
    free_txt = [codec.decode(g) for g in all_gen]
    res["free_cer"] = text_metrics(free_txt, ref)["cer_dan"]
    res["first_divergence"] = {"lines": len(sub), **div, "examples_tokens_only": examples}
    os.makedirs(DIAG, exist_ok=True)
    json.dump(res, open(os.path.join(DIAG, f"tf_{a.tag}.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in res.items() if k not in ("tf_accuracy_by_position",)}, indent=1, ensure_ascii=False))


def cmd_overfit(a):
    """PIPELINE_OVERFIT_DIAGNOSTIC (not a scientific result): overfit a fixed TRAIN-only subset and evaluate free
    generation on the same subset. Weights are not kept."""
    import random
    from hand_paper_v1.metrics.text import text_metrics
    from hand_paper_v1.postprocess.mt5 import _batches, correct_texts, eq52_loss
    random.seed(0), np.random.seed(0), torch.manual_seed(0)
    dev = torch.device("cuda")
    codec, model = _load(BASE, dev)
    tr, _, _ = _rows()
    sub = random.Random(0).sample(tr, a.n)
    src, ref = [r["src"] for r in sub], [r["tgt"] for r in sub]
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    lay = torch.tensor([-1], device=dev)
    rng, step, log = random.Random(1), 0, []
    eos = codec.tok.eos_token_id
    for ep in range(1, a.max_epochs + 1):
        model.train()
        for b, _ in _batches(sub, codec, 32, a.max_len, rng, 0.0, True):          # target = GT (not the OCR input)
            b = {k: v.to(dev) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, parts = eq52_loss(model, b, lay, [1.0, 0.0, 0.0])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); step += 1
        if ep % a.eval_every == 0:
            out = correct_texts(model, codec, src, 64, a.max_len, 1)
            enc = [codec.encode(x, a.max_len) for x in src]
            m = text_metrics(out, ref)
            with torch.no_grad():                                                  # EOS termination of free generation
                term = 0
                for k in range(0, len(enc), 64):
                    e = enc[k:k + 64]; Lm = max(map(len, e)); pad = codec.tok.pad_token_id
                    ids = torch.tensor([x + [pad] * (Lm - len(x)) for x in e], device=dev)
                    g = model.generate(input_ids=ids, attention_mask=(ids != pad).long(), max_new_tokens=a.max_len,
                                       num_beams=1, do_sample=False)
                    term += sum(eos in x[1:] for x in g.tolist())
            e = {"epoch": ep, "step": step, "train_ce": parts["ce"], "free_cer": m["cer_dan"], "free_wer": m["wer_dan"],
                 "eos_termination": term / len(src), "exact_lines": sum(o == r for o, r in zip(out, ref)),
                 "sentinel_outputs": sum("<extra_id_" in o for o in out)}
            log.append(e); print(json.dumps(e), flush=True)
            if m["cer_dan"] <= 0.01 and e["eos_termination"] >= 0.99:
                break
    res = {"label": "PIPELINE_OVERFIT_DIAGNOSTIC - NOT A SCIENTIFIC RESULT", "pairs": a.n, "source": "fixed mT5-train subset",
           "lr": a.lr, "max_epochs": a.max_epochs, "final": log[-1] if log else None,
           "verified": bool(log) and log[-1]["free_cer"] <= 0.01 and log[-1]["eos_termination"] >= 0.99, "log": log}
    os.makedirs(DIAG, exist_ok=True)
    json.dump(res, open(os.path.join(DIAG, "overfit_pipeline_diagnostic.json"), "w"), indent=1)
    print("VERIFIED" if res["verified"] else "NOT VERIFIED")


def _error_classes(ocr, gt):
    """Per-class error counts of an OCR string against GT (editops ocr -> gt)."""
    import Levenshtein
    from collections import Counter
    from hand_paper_v1.postprocess.mt5_recovery import DIACRITIC
    c = Counter()
    hist = lambda ch: ch in DIACRITIC or (not ch.isascii() and ch.isalpha())
    for op, i, j in Levenshtein.editops(ocr, gt):
        if op == "replace":
            o, g = ocr[i], gt[j]
            k = ("o/a" if {o, g} == {"o", "a"} else "m/n" if {o, g} == {"m", "n"} else "case" if o.lower() == g.lower()
                 else "space" if " " in (o, g) else "diacritic/historic" if hist(o) or hist(g)
                 else "punctuation" if not (o.isalnum() and g.isalnum()) else "other substitution")
        elif op == "delete":                                       # OCR has an extra character
            o = ocr[i]
            k = "space inserted" if o == " " else "punctuation inserted" if not o.isalnum() else "diacritic/historic" if hist(o) else "letter/digit inserted"
        else:                                                      # OCR misses a GT character
            g = gt[j]
            k = "space deleted" if g == " " else "punctuation deleted" if not g.isalnum() else "diacritic/historic" if hist(g) else "letter/digit deleted"
        c[k] += 1
    return c


def cmd_errtypes(a):
    """Error-type effectiveness of a corrector on mT5-dev (outputs written by mt5_recovery eval)."""
    from collections import Counter
    o = json.load(open(os.path.join(CK, a.tag, "dev_outputs_b1.json")))
    before, fixed, new = Counter(), Counter(), Counter()
    for s_, out, g in zip(o["src"], o["out"], o["ref"]):
        b, af = _error_classes(s_, g), _error_classes(out, g)
        for k in set(b) | set(af):
            before[k] += b[k]; fixed[k] += max(0, b[k] - af[k]); new[k] += max(0, af[k] - b[k])
    res = {k: {"errors_before": before[k], "fixed": fixed[k], "newly_introduced": new[k], "net_change": new[k] - fixed[k]}
           for k in sorted(set(before) | set(new), key=lambda k: -before[k])}
    json.dump(res, open(os.path.join(OUT, f"errtypes_{a.tag}.json"), "w"), indent=1)
    for k, v in res.items():
        print(f"{k:24s} {v}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tokens", "tf", "overfit", "errtypes"])
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-epochs", type=int, default=300)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--ckpt", default=BASE)
    ap.add_argument("--tag", default="base")
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--n-div", type=int, default=100)
    a = ap.parse_args()
    {"tokens": cmd_tokens, "tf": cmd_tf, "overfit": cmd_overfit, "errtypes": cmd_errtypes}[a.cmd](a)


if __name__ == "__main__":
    main()
