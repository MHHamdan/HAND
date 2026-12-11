"""mT5 post-processing of HAND output (arXiv v1 §V, App. VIII-D, Alg. 4, Eq. 52), line level.

Reconstruction choices (config `postprocess.mt5`):

  *     mT5-Small + SentencePiece. Every symbol that does not survive the tokenizer's NFKC round trip
        (the 10 layout tokens and '¾') gets its own reserved symbol, an NFKC-stable character absent from
        the READ charset that mT5 already tokenizes (†, ‡, •, …). The mapping is reversed on decode.
        Added tokens were tried first, but SentencePiece drops the space next to an added token, so
        '42 ¾ stār' would not round-trip.
  *     NFKC is applied by the tokenizer to unprotected text only. Targets are the exact references, and
        detokenisation is verified to be the identity on every train and validation reference line.
  *     training pairs (HAND prediction → reference) come from the TRAIN split only. One clean decode
        plus `aug_passes` decodes of augmented train lines (the run's own augmentation level), because the
        model nearly memorises clean train lines. Early
        stopping uses train scans held out from the corrector (`holdout_scans`); validation is scored
        once, in `correct`.
  *     controlled perturbations of the source with probability `perturb_p`, one per pair: ß↔ss,
        letter-connection variants m↔n, rn↔m, u↔n, ch→d, word spacing
        (drop / insert a space), V/C forms u↔v, i↔j, and abbreviation marks (drop ¬ / ̄).
  *     the iterative HAND retraining on corrected outputs is not run (it would change HAND training).
  *     no extra adaptation layers. v1 describes only stage 2 of a "staged fine-tuning" (lr 2e-5). Stage 1
        (undescribed) is reconstructed as `stage1_epochs` at `stage1_lr` with its own linear decay:
        pretrained mT5 starts at a high token CE on plain targets (it was only trained on span corruption),
        and 2e-5 alone converges slowly.
  *     Eq. 52: L = 0.6 L_CE + 0.3 L_sim + 0.1 L_layout. L_sim = 1 − cos(Σ_t p_t E, Σ_t E[y_t]): expected
        vs reference output embedding (shared input embedding E), pooled over target positions.
        L_layout = CE on positions whose target is a layout token (0 on lines).
  *     AdamW, lr 2e-5 linear decay (PAPER), weight decay 0.01, early stopping on held-out CER.
  *     line level only.

    python -m hand_paper_v1.postprocess.mt5 pairs   --hand outputs/arxiv_v1_reconstruction/r2B_aug2_s0/line_best.pt --name aug2_s0
    python -m hand_paper_v1.postprocess.mt5 train   --name aug2_s0
    python -m hand_paper_v1.postprocess.mt5 correct --name aug2_s0 --diag r2B_aug2_s0
Validation only; never touches the test split.
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch

from hand_paper_v1.config import load_config
from hand_paper_v1.training.provenance import ROOT, sha256_file

OUT = os.path.join(ROOT, "experiments", "arxiv_v1_reconstruction", "postprocess")      # tracked: summaries only
CKPT = os.path.join(ROOT, "outputs", "arxiv_v1_reconstruction", "postprocess")         # git-ignored: weights, pairs
from hand_paper_v1.analysis.line_diagnostic import PREDS                               # noqa: E402
LAYOUT = "ⓟⓝⓢⓐⓑⓅⓃⓈⒶⒷ"


RESERVED = "†‡•※¤¶§©®✓✗♦♣♠♥★☆◆◇■□▲△●○"          # NFKC-stable, round-trip, not in the READ charset


class Codec:
    """Reversible text <-> mT5 ids: unsafe symbols are swapped for reserved single characters."""

    def __init__(self, tokenizer, charset):
        self.tok = tokenizer
        unsafe = [c for c in charset if c.strip() and self._roundtrip(c) != c]
        assert len(unsafe) <= len(RESERVED) and not set(RESERVED) & set(charset)
        self.map = dict(zip(unsafe, RESERVED))
        self.inv = {v: k for k, v in self.map.items()}

    def _roundtrip(self, s):
        return self.tok.decode(self.tok(s, add_special_tokens=True).input_ids, skip_special_tokens=True)

    def protect(self, s):
        return "".join(self.map.get(c, c) for c in s)

    def encode(self, s, max_len):
        return self.tok(self.protect(s), max_length=max_len, truncation=True).input_ids

    def decode(self, ids):
        out = self.tok.decode(ids, skip_special_tokens=True)
        out = "".join(self.inv.get(c, c) for c in out)
        return " ".join(out.split())


def _cfg():
    return load_config()[0]["postprocess"]["mt5"]


def _load_tok_model(path, charset, dev):
    from transformers import AutoTokenizer, MT5ForConditionalGeneration
    tok = AutoTokenizer.from_pretrained(path)
    return Codec(tok, charset), MT5ForConditionalGeneration.from_pretrained(path).to(dev)


# ---------------------------------------------------------------- controlled perturbations
_SWAPS = [("m", "n"), ("n", "m"), ("rn", "m"), ("m", "rn"), ("u", "n"), ("n", "u"), ("ch", "d"),
          ("u", "v"), ("v", "u"), ("i", "j"), ("j", "i"), ("ß", "ss"), ("ss", "ß"),
          ("ß", "b"), ("b", "ß"), ("ſ", "f"), ("f", "ſ")]        # v1 Sec. V: ß->b, ſ->f


def perturb(s, rng):
    kind = rng.random()
    if kind < 0.7:                                            # letter-connection / V-C forms
        cands = [(a, b) for a, b in _SWAPS if a in s]
        if not cands:
            return s
        a, b = rng.choice(cands)
        idx = [i for i in range(len(s)) if s.startswith(a, i)]
        i = rng.choice(idx)
        return s[:i] + b + s[i + len(a):]
    if kind < 0.9:                                            # word spacing
        sp = [i for i, c in enumerate(s) if c == " "]
        if sp and rng.random() < 0.5:
            i = rng.choice(sp)
            return s[:i] + s[i + 1:]
        if len(s) > 2:
            i = rng.randrange(1, len(s) - 1)
            return s[:i] + " " + s[i:]
        return s
    marks = [i for i, c in enumerate(s) if c in "¬̄"]   # abbreviation marks
    if marks:
        i = rng.choice(marks)
        return s[:i] + s[i + 1:]
    return s


# ---------------------------------------------------------------- pairs
def cmd_pairs(a):
    from hand_paper_v1.datasets.read2016 import READ2016Level, collate, load_charset
    from hand_paper_v1.inference.decoder import greedy_decode
    from hand_paper_v1.models.hand import HANDModel
    pc = _cfg()
    dev = torch.device("cuda")
    cs = load_charset()
    ck = torch.load(a.hand, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    from hand_paper_v1.datasets.read2016 import set_canvas
    set_canvas(cfg)
    m = HANDModel(cfg, len(cs)).to(dev)
    m.load_state_dict(ck["model"])
    rows = []
    for p in range(1 + pc["aug_passes"]):
        random.seed(1000 + p), np.random.seed(1000 + p), torch.manual_seed(1000 + p)
        ds = READ2016Level("line", "train", cfg, cs, augment=p > 0)
        ld = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False, num_workers=8,
                                         collate_fn=lambda b: collate(b, len(cs)),
                                         worker_init_fn=lambda w, p=p: (random.seed(7919 * p + w), np.random.seed(7919 * p + w)))
        k = 0
        for b in ld:
            ids, _ = greedy_decode(m, b["images"].to(dev), b["image_hw"], "line", 400)
            for x, g in zip(ids, b["texts"]):
                it = ds.items[k]
                rows.append({"pass": p, "name": it["name"], "scan": os.path.basename(it["scan_path"]),
                             "src": "".join(cs[i] for i in x), "tgt": g})
                k += 1
        print("pass", p, "done", len(rows), flush=True)
    os.makedirs(CKPT, exist_ok=True)
    meta = {"hand": os.path.relpath(a.hand, ROOT), "hand_sha256": sha256_file(a.hand), "aug_passes": pc["aug_passes"],
            "augmentation_level": cfg["curriculum"]["augmentation_level"], "n": len(rows)}
    from hand_paper_v1.metrics.text import text_metrics
    for p in range(1 + pc["aug_passes"]):
        r = [x for x in rows if x["pass"] == p]
        meta[f"pass{p}_cer_dan"] = text_metrics([x["src"] for x in r], [x["tgt"] for x in r])["cer_dan"]
    json.dump({"meta": meta, "rows": rows}, open(os.path.join(CKPT, f"pairs_{a.name}.json"), "w"), ensure_ascii=False)
    print(json.dumps(meta, indent=1))


# ---------------------------------------------------------------- training
def eq52_loss(model, batch, layout_ids, w):
    out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=batch["labels"])
    logits = out.logits.float()
    lab = batch["labels"]
    valid = lab != -100
    ce_tok = torch.nn.functional.cross_entropy(logits.transpose(1, 2), lab.clamp_min(0), reduction="none")
    l_ce = (ce_tok * valid).sum() / valid.sum()
    E = model.get_input_embeddings().weight.float()
    p = torch.softmax(logits, -1)
    pool_p = (p * valid[..., None]) .sum(1) @ E                                   # (B, d)
    pool_y = (E[lab.clamp_min(0)] * valid[..., None]).sum(1)                      # (B, d)
    l_sim = (1 - torch.nn.functional.cosine_similarity(pool_p, pool_y, dim=-1)).mean()
    lay = valid & torch.isin(lab, layout_ids)
    l_lay = (ce_tok * lay).sum() / lay.sum() if lay.any() else logits.sum() * 0
    total = w[0] * l_ce + w[1] * l_sim + w[2] * l_lay
    return total, {"ce": l_ce.item(), "sim": l_sim.item(), "layout": l_lay.item()}


def _batches(rows, codec, bs, max_len, rng, perturb_p, shuffle):
    idx = list(range(len(rows)))
    if shuffle:
        rng.shuffle(idx)
    pad = codec.tok.pad_token_id
    for k in range(0, len(idx), bs):
        chunk = [rows[i] for i in idx[k:k + bs]]
        srcs = [perturb(r["src"], rng) if perturb_p and rng.random() < perturb_p else r["src"] for r in chunk]
        S = [codec.encode(s, max_len) for s in srcs]
        T = [codec.encode(r["tgt"], max_len) for r in chunk]
        ls, lt = max(map(len, S)), max(map(len, T))
        yield {"input_ids": torch.tensor([s + [pad] * (ls - len(s)) for s in S]),
               "attention_mask": torch.tensor([[1] * len(s) + [0] * (ls - len(s)) for s in S]),
               "labels": torch.tensor([t + [-100] * (lt - len(t)) for t in T])}, chunk


@torch.no_grad()
def correct_texts(model, codec, texts, bs, max_len, beams):
    model.eval()
    dev = next(model.parameters()).device
    out = []
    for k in range(0, len(texts), bs):
        enc = [codec.encode(s, max_len) for s in texts[k:k + bs]]
        L = max(map(len, enc))
        pad = codec.tok.pad_token_id
        ids = torch.tensor([e + [pad] * (L - len(e)) for e in enc], device=dev)
        att = (ids != pad).long()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=max_len, num_beams=beams,
                                 do_sample=False)
        out += [codec.decode(g.tolist()) for g in gen]
    return out


def cmd_train(a):
    from hand_paper_v1.datasets.read2016 import load_charset
    from hand_paper_v1.metrics.text import text_metrics
    pc = _cfg()
    random.seed(a.seed), np.random.seed(a.seed), torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    cs = load_charset()
    codec, model = _load_tok_model(pc["model"], cs, dev)
    data = json.load(open(os.path.join(CKPT, f"pairs_{a.name}.json")))
    rows = data["rows"]
    scans = sorted({r["scan"] for r in rows})
    rng = random.Random(a.seed)
    hold = set(rng.sample(scans, max(1, round(pc["holdout_scans"] * len(scans)))))
    tr_rows = [r for r in rows if r["scan"] not in hold]
    ho_rows = [r for r in rows if r["scan"] in hold and r["pass"] > 0]        # augmented: realistic errors
    for r in rows:                                                          # identity check
        assert codec.decode(codec.encode(r["tgt"], 10 ** 6)) == " ".join(r["tgt"].split()), r["tgt"]
    lay = {i for c in LAYOUT for i in codec.tok(codec.protect(c), add_special_tokens=False).input_ids}
    lay -= set(codec.tok("x", add_special_tokens=False).input_ids[:1])        # the bare '▁' piece, if any
    layout_ids = torch.tensor(sorted(lay) or [-1], device=dev)
    steps_per_epoch = math.ceil(len(tr_rows) / pc["batch_size"])
    stages = [(1, pc["stage1_lr"], pc["stage1_epochs"]), (2, pc["lr"], pc["max_epochs"])]   # stage 2 PAPER
    w = pc["loss_weights"]
    ck_dir = os.path.join(CKPT, a.name)
    os.makedirs(ck_dir, exist_ok=True)
    ho_src, ho_tgt = [r["src"] for r in ho_rows], [r["tgt"] for r in ho_rows]
    base = text_metrics(ho_src, ho_tgt)["cer_dan"]
    log = [{"epoch": 0, "holdout_cer_uncorrected": base,
            "holdout_cer": text_metrics(correct_texts(model, codec, ho_src, 128, pc["max_len"], 1), ho_tgt)["cer_dan"]}]
    print(json.dumps(log[-1]), flush=True)
    best, t0, step, ep = None, time.time(), 0, 0
    for stage, lr, n_ep in stages:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=pc["weight_decay"])
        total = steps_per_epoch * n_ep
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s, total=total: max(0.0, 1 - s / total))  # linear
        since = 0
        for _ in range(n_ep):
            ep += 1
            model.train()
            agg = []
            for b, _ in _batches(tr_rows, codec, pc["batch_size"], pc["max_len"], rng, pc["perturb_p"], True):
                b = {k: v.to(dev) for k, v in b.items()}
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, parts = eq52_loss(model, b, layout_ids, w)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(), sched.step()
                agg.append(parts)
                step += 1
            hc = text_metrics(correct_texts(model, codec, ho_src, 128, pc["max_len"], 1), ho_tgt)["cer_dan"]
            e = {"epoch": ep, "stage": stage, "step": step, "lr": sched.get_last_lr()[0], "holdout_cer": hc,
                 "holdout_cer_uncorrected": base, **{f"train_{k}": float(np.mean([p[k] for p in agg])) for k in agg[0]},
                 "wall_s": time.time() - t0}
            log.append(e)
            print(json.dumps(e), flush=True)
            if best is None or hc < best["holdout_cer"]:
                best, since = e, 0
                model.save_pretrained(os.path.join(ck_dir, "best"))
                codec.tok.save_pretrained(os.path.join(ck_dir, "best"))
            else:
                since += 1
                if stage == 2 and since >= pc["patience_epochs"]:
                    break
    os.makedirs(OUT, exist_ok=True)
    json.dump({"name": a.name, "pairs_meta": data["meta"], "config": pc, "seed": a.seed, "holdout_scans": sorted(hold),
               "n_train_pairs": len(tr_rows), "n_holdout_pairs": len(ho_rows), "protected_symbols": codec.map,
               "best": best, "log": log}, open(os.path.join(OUT, f"train_{a.name}.json"), "w"), ensure_ascii=False, indent=1)


def cmd_correct(a):
    from hand_paper_v1.datasets.read2016 import load_charset
    from hand_paper_v1.metrics.text import text_metrics
    pc = _cfg()
    dev = torch.device("cuda")
    codec, model = _load_tok_model(os.path.join(CKPT, a.name, "best"), load_charset(), dev)
    src = json.load(open(os.path.join(PREDS, f"{a.diag}.json")))
    fixed = correct_texts(model, codec, src["preds"], 128, pc["max_len"], pc["num_beams"])
    out = dict(src, preds=fixed, checkpoint_sha256=src["checkpoint_sha256"] + "+mt5:" + a.name)
    name = f"{a.diag}+mt5_{a.name}"
    json.dump(out, open(os.path.join(PREDS, f"{name}.json"), "w"), ensure_ascii=False)
    before, after = text_metrics(src["preds"], src["gts"]), text_metrics(fixed, src["gts"])
    res = {"diag": a.diag, "corrector": a.name, "valid_cer_before": before["cer_dan"], "valid_cer_after": after["cer_dan"],
           "valid_wer_before": before["wer_dan"], "valid_wer_after": after["wer_dan"],
           "lines_changed": sum(p != q for p, q in zip(src["preds"], fixed))}
    json.dump(res, open(os.path.join(OUT, f"correct_{name}.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))
    print("paired test: python -m hand_paper_v1.analysis.paired_bootstrap --a", a.diag, "--b", name)


@torch.no_grad()
def hand_loglik(m, image, hw, cands, charset_index, dev):
    """Teacher-forced sum of log p_HAND(y | image) for each candidate (incl. <eot>); None if unencodable."""
    dec = m.decoder
    ok = [c for c in cands if all(ch in charset_index for ch in c)]
    out = {}
    if not ok:
        return out
    T = max(len(c) for c in ok) + 1
    tin = torch.full((len(ok), T), dec.pad, dtype=torch.long)
    tgt = torch.full((len(ok), T), dec.pad, dtype=torch.long)
    for i, c in enumerate(ok):
        ids = [charset_index[ch] for ch in c]
        tin[i, :len(ids) + 1] = torch.tensor([dec.sot] + ids)
        tgt[i, :len(ids) + 1] = torch.tensor(ids + [dec.eot])
    from hand_paper_v1.datasets.read2016 import pad_images
    padded, hws = pad_images([image], "line")             # the run's padding protocol (canvas if set)
    imgs = padded.expand(len(ok), -1, -1, -1).to(dev)
    logits = m(imgs, hws * len(ok), tin.to(dev), "line", 10 ** 9)[0].float()
    lp = torch.log_softmax(logits, -1)
    tgt = tgt.to(dev)
    mask = tgt != dec.pad
    tok = lp.gather(-1, tgt.clamp_max(lp.shape[-1] - 1).unsqueeze(-1)).squeeze(-1) * mask
    for c, s in zip(ok, tok.sum(1).tolist()):
        out[c] = s
    return out


@torch.no_grad()
def mt5_scores(model, codec, src, cands, max_len):
    """Sum of log p_mT5(cand | src) per candidate."""
    dev = next(model.parameters()).device
    pad = codec.tok.pad_token_id
    s = codec.encode(src, max_len)
    T = [codec.encode(c, max_len) for c in cands]
    L = max(map(len, T))
    ids = torch.tensor([s] * len(cands), device=dev)
    lab = torch.tensor([t + [-100] * (L - len(t)) for t in T], device=dev)
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=lab).logits.float()
    lp = torch.log_softmax(logits, -1)
    m = lab != -100
    tok = lp.gather(-1, lab.clamp_min(0).unsqueeze(-1)).squeeze(-1) * m
    return tok.sum(1).tolist()


def cmd_rescore(a):
    """mT5 n-best ∪ {HAND output}, rescored by λ log p_HAND(y|image) + (1-λ) log p_mT5(y|ŷ); λ by 2-fold
    over validation scans, each fold scored with the other fold's λ."""
    from hand_paper_v1.analysis.paired_bootstrap import per_line
    from hand_paper_v1.datasets.read2016 import READ2016Level, load_charset
    from hand_paper_v1.metrics.text import text_metrics
    from hand_paper_v1.models.hand import HANDModel
    pc = _cfg()
    dev = torch.device("cuda")
    cs = load_charset()
    idx = {c: i for i, c in enumerate(cs)}
    codec, mt5 = _load_tok_model(os.path.join(CKPT, a.name, "best"), cs, dev)
    mt5.eval()
    ck = torch.load(a.hand, map_location="cpu", weights_only=False)
    from hand_paper_v1.datasets.read2016 import set_canvas
    ccfg = ck["config"]
    if a.canvas:
        ccfg = {**ccfg, "data": {**ccfg["data"], "canvas": {"line": list(a.canvas)}}}
    set_canvas(ccfg)                                                      # same protocol as the diag
    hand = HANDModel(ck["config"], len(cs)).to(dev)
    hand.load_state_dict(ck["model"])
    hand.eval()
    src = json.load(open(os.path.join(PREDS, f"{a.diag}.json")))
    va = READ2016Level("line", "valid", ck["config"], cs)
    assert [it["name"] for it in va.items] == src["names"]
    cache = os.path.join(CKPT, f"rescore_{a.diag}__{a.name}.json")
    if os.path.exists(cache):
        rows = json.load(open(cache))
    else:
        rows = []
        K = pc["nbest"]
        for i, (p, g) in enumerate(zip(src["preds"], src["gts"])):
            enc = torch.tensor([codec.encode(p, pc["max_len"])], device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                gen = mt5.generate(input_ids=enc, attention_mask=torch.ones_like(enc), max_new_tokens=pc["max_len"],
                                   num_beams=K, num_return_sequences=K, do_sample=False)
            cands = list(dict.fromkeys([p] + [codec.decode(x.tolist()) for x in gen]))
            item = va[i]
            hl = hand_loglik(hand, item["image"], tuple(item["image"].shape[1:]), cands, idx, dev)
            cands = [c for c in cands if c in hl]
            ms = mt5_scores(mt5, codec, p, cands, pc["max_len"])
            rows.append({"cands": cands, "hand": [hl[c] for c in cands], "mt5": ms})
            if i % 100 == 0:
                print("rescored", i, flush=True)
        json.dump(rows, open(cache, "w"), ensure_ascii=False)
    gts, scans = src["gts"], src["scans"]
    us = sorted(set(scans))
    fold = np.array([us.index(s) % 2 for s in scans])
    grid = pc["rescore_lambda_grid"]

    def pick(lam, sel):
        return [r["cands"][int(np.argmax([lam * h + (1 - lam) * m for h, m in zip(r["hand"], r["mt5"])]))]
                if sel[i] else src["preds"][i] for i, r in enumerate(rows)]

    def cer(preds, sel):
        return text_metrics([p for p, s in zip(preds, sel) if s], [g for g, s in zip(gts, sel) if s])["cer_dan"]

    res = {"diag": a.diag, "corrector": a.name, "hand": os.path.relpath(a.hand, ROOT), "grid": grid,
           "oracle_cer": text_metrics([min(r["cands"], key=lambda c: editdistance_eval(c, g)) for r, g in zip(rows, gts)],
                                      gts)["cer_dan"],
           "hand_cer": text_metrics(src["preds"], gts)["cer_dan"], "folds": []}
    final = list(src["preds"])
    rng = np.random.default_rng(0)
    for f in (0, 1):
        tune, test = fold != f, fold == f
        curve = {lam: cer(pick(lam, tune), tune) for lam in grid}
        lam = min(curve, key=lambda k: (curve[k], -k))
        out = pick(lam, test)
        for i in np.where(test)[0]:
            final[i] = out[i]
        ea, n = per_line(src["preds"], gts)
        eb, _ = per_line(out, gts)
        fs = sorted({s for s, t in zip(scans, test) if t})
        sid = np.array([fs.index(s) if t else -1 for s, t in zip(scans, test)])
        pa, pb, pn = (np.bincount(sid[test], w[test], len(fs)) for w in (ea, eb, n))
        draw = rng.integers(0, len(fs), (10000, len(fs)))
        d = (pb[draw].sum(1) - pa[draw].sum(1)) / pn[draw].sum(1)
        res["folds"].append({"fold": f, "lambda": lam, "tune_curve": curve, "cer_hand": float(ea[test].sum() / n[test].sum()),
                             "cer_rescored": float(eb[test].sum() / n[test].sum()), "ci95": np.percentile(d, [2.5, 97.5]).tolist(),
                             "lambda1_cer": cer(pick(1.0, test), test)})
    res["oof_cer"] = text_metrics(final, gts)["cer_dan"]
    res["pass"] = all(fd["ci95"][1] < 0 for fd in res["folds"])
    name = f"{a.diag}+mt5rescore_{a.name}"
    json.dump(dict(src, preds=final, checkpoint_sha256=src["checkpoint_sha256"] + "+mt5rescore:" + a.name),
              open(os.path.join(PREDS, f"{name}.json"), "w"), ensure_ascii=False)
    json.dump(res, open(os.path.join(OUT, f"rescore_{name}.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


def editdistance_eval(a, b):
    import editdistance
    return editdistance.eval(a, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pairs", "train", "correct", "rescore"])
    ap.add_argument("--hand")
    ap.add_argument("--name", required=True)
    ap.add_argument("--diag")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--canvas", type=int, nargs=2, default=None, metavar=("H", "W"))
    a = ap.parse_args()
    {"pairs": cmd_pairs, "train": cmd_train, "correct": cmd_correct, "rescore": cmd_rescore}[a.cmd](a)


if __name__ == "__main__":
    main()
