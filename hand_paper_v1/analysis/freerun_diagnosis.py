"""Free-running skip diagnosis. No training; dev_document only by default.

Instrumented greedy decoding of one checkpoint. Ground-truth line boxes and the reference text are used only
post hoc, to label what happened. They never enter decoding, except in the explicit counterfactual runs, where
forcing tokens is the point of the experiment. Summary JSON goes to experiments/paragraph_recovery/eval/; per-step
traces with READ text go only to the git-ignored outputs/.

    python -m hand_paper_v1.analysis.freerun_diagnosis --ckpt PT --split dev_document --name prT_box00
"""
import argparse
import json
import math
import os

import Levenshtein
import numpy as np
import torch

from hand_paper_v1.datasets.read2016 import READ2016Level, collate, fractional_boxes, load_charset, set_canvas
from hand_paper_v1.inference.decoder import _caps, set_length_cap
from hand_paper_v1.models.encoder import HANDEncoder
from hand_paper_v1.models.hand import HANDModel
from hand_paper_v1.models.hierarchical_fusion import HANDCombinedCrossAttention
from hand_paper_v1.training.box_supervision import line_masks
from hand_paper_v1.training.provenance import ROOT, sha256_file


# ---------------------------------------------------------------------------------------------------------------- decode
@torch.no_grad()
def decode(m, enc, cap, nl_id, prefix=None, force=None):
    """Greedy decoding with optional forced prefix tokens and forced tokens at given steps.
    Returns tokens and per-step records (prob, top3, p_nl, p_eos, attention vector)."""
    levels, key_pad, c, state = enc
    dec = m.decoder
    attns = [x for x in m.modules() if isinstance(x, HANDCombinedCrossAttention)]
    final = m.decoder.layers[-1].cross.attn
    for a in attns:
        a.kv_memo = {}
    cache, last, out, rec = [], torch.full((1, 1), dec.sot, dtype=torch.long, device=key_pad.device), [], []
    prefix, force = prefix or [], force or {}
    for t in range(cap):
        for a in final:
            a.keep_attn = []
        logits = dec.step(last, cache, levels, key_pad, state)
        att = torch.stack([x[0, 0] for a in final for x in a.keep_attn]).float().mean(0).cpu()   # (L,)
        for a in final:
            a.keep_attn = None
        p = torch.softmax(logits[0].float(), -1)
        top = torch.topk(p, 3)
        if t < len(prefix):
            nxt = prefix[t]
        elif t in force:
            nxt = force[t]
        else:
            nxt = int(top.indices[0])
        rec.append({"p": float(p[nxt]), "top": [(int(i), float(v)) for i, v in zip(top.indices, top.values)],
                    "p_nl": float(p[nl_id]), "p_eos": float(p[dec.eot]), "ent": float(-(p * torch.log(p + 1e-12)).sum()),
                    "att": att, "forced": t < len(prefix) or t in force})
        if nxt == dec.eot:
            break
        out.append(nxt)
        last = torch.tensor([[nxt]], device=key_pad.device)
    for a in attns:
        a.kv_memo = None
    return out, rec


# ------------------------------------------------------------------------------------------------------------- alignment
def align_lines(pred, ref):
    """Edit-distance alignment over lines. Returns ops [(op, pi, ri)] with op in match/sub/ins/del."""
    P, R = len(pred), len(ref)
    cost = lambda a, b: Levenshtein.distance(a, b) / max(1, len(a), len(b))
    D = np.zeros((P + 1, R + 1))
    D[:, 0], D[0, :] = np.arange(P + 1) * 0.9, np.arange(R + 1) * 0.9
    for i in range(1, P + 1):
        for j in range(1, R + 1):
            D[i, j] = min(D[i - 1, j - 1] + cost(pred[i - 1], ref[j - 1]), D[i - 1, j] + 0.9, D[i, j - 1] + 0.9)
    ops, i, j = [], P, R
    while i > 0 or j > 0:
        if i > 0 and j > 0 and abs(D[i, j] - (D[i - 1, j - 1] + cost(pred[i - 1], ref[j - 1]))) < 1e-9:
            ops.append(("match" if cost(pred[i - 1], ref[j - 1]) < 0.5 else "sub", i - 1, j - 1)); i, j = i - 1, j - 1
        elif i > 0 and abs(D[i, j] - (D[i - 1, j] + 0.9)) < 1e-9:
            ops.append(("ins", i - 1, None)); i -= 1
        else:
            ops.append(("del", None, j - 1)); j -= 1
    return ops[::-1]


def structural_events(pred_lines, ref_lines):
    ops = align_lines(pred_lines, ref_lines)
    skips = [r for o, p, r in ops if o == "del"]
    extras = [p for o, p, r in ops if o == "ins"]
    dups = [k for k in range(1, len(pred_lines)) if len(pred_lines[k]) >= 4 and pred_lines[k] == pred_lines[k - 1]]
    first = next(((o, p, r) for o, p, r in ops if o in ("del", "ins")), None)
    return ops, skips, extras, dups, first


# ------------------------------------------------------------------------------------------------------------- geometry
def att_geometry(att, masks, Wp):
    """expected row and assigned GT line (argmax mass over line masks)."""
    L = att.numel()
    rows = torch.arange(L) // Wp
    yhat = float((att * rows).sum())
    mass = (masks.float() * att).sum(-1)
    return yhat, int(mass.argmax()), mass


def line_spans(tokens, nl):
    """[(start_step, end_step)] of each generated line (end exclusive), in decode steps."""
    spans, s = [], 0
    for k, t in enumerate(tokens):
        if t == nl:
            spans.append((s, k)); s = k + 1
    spans.append((s, len(tokens)))
    return spans


# ------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="dev_document", choices=["dev_document", "dev_internal", "valid"])
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    cs, dev = load_charset(), torch.device("cuda")
    nl = cs.index("\n")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    set_canvas(cfg)
    set_length_cap(cfg, cs)
    m = HANDModel(cfg, len(cs)).to(dev)
    m.load_state_dict(ck["model"])
    m.eval()
    m.decoder.newline_id = cs.index("\n")
    ds = READ2016Level("paragraph", a.split, cfg, cs)
    enc_tok = lambda s: [cs.index(ch) for ch in s]
    dec_tok = lambda t: "".join(cs[i] for i in t if i < len(cs))

    S = {"n": 0, "structural": 0, "skip_par": 0, "dup_par": 0, "extra_par": 0, "wrong_lc": 0, "classes": {},
         "first_line_idx": [], "by_len": {}, "cf": {k: [0, 0] for k in ("A", "B", "C")}, "cfD": [],
         "nl_tp": 0, "nl_fp": 0, "nl_fn": 0, "trans": {"normal": 0, "stall": 0, "one_jump": 0, "multi_jump": 0, "backward": 0},
         "conf": {"normal": [], "skip": [], "dup": []}, "pnl": {"correct": [], "skip": [], "dup": []},
         "omission_skips": 0, "correct_nl_jump": 0, "windows": [],
         "post_nl": {"correct": 0, "jump": 0, "same_or_back": 0},
         "cont": {"correct": 0, "skip": 0, "duplicate": 0, "char_divergence": 0}}
    traces = []
    for i in range(len(ds)):
        item, smp = ds.items[i], ds[i]
        b = collate([smp], len(cs))
        x, hw = b["images"].to(dev), b["image_hw"]
        enc = m.encode(x, hw, "paragraph", 10 ** 9)
        cap = _caps(m, hw, "paragraph", cfg["inference"]["max_tokens"])[0]
        H, W = hw[0]
        Hp, Wp = HANDEncoder.feature_size(x.shape[-2], x.shape[-1], m.encoder.trunk_width_reduction, 1)
        masks = line_masks([fractional_boxes(item["lines"], 0, H, W)], hw, x.shape[-2:], m.encoder.trunk_width_reduction)[0]
        ref = item["text"]
        ref_lines = ref.split("\n")
        toks, rec = decode(m, enc, cap, nl)
        pred = dec_tok(toks)
        pred_lines = pred.split("\n")
        ops, skips, extras, dups, first = structural_events(pred_lines, ref_lines)
        nb = len(ref_lines)
        bucket = "1" if nb == 1 else "2" if nb == 2 else "3-5" if nb <= 5 else "6-10" if nb <= 10 else ">10"
        S["n"] += 1
        bl = S["by_len"].setdefault(bucket, [0, 0])
        bl[0] += 1
        # newline precision / recall via character alignment
        for op, i1, i2, j1, j2 in Levenshtein.opcodes(pred, ref):
            if op == "equal":
                S["nl_tp"] += pred[i1:i2].count("\n")
            else:
                S["nl_fp"] += pred[i1:i2].count("\n")
                S["nl_fn"] += ref[j1:j2].count("\n")
        # per generated line geometry and transitions (labels from GT boxes, post hoc)
        spans = line_spans(toks, nl)
        line_gt = []
        for s0, s1 in spans:
            if s1 > s0:
                att = torch.stack([rec[t]["att"] for t in range(s0, min(s1, len(rec)))]).mean(0)
                line_gt.append(att_geometry(att, masks, Wp)[1])
            else:
                line_gt.append(None)
        for k in range(1, len(line_gt)):
            if line_gt[k] is None or line_gt[k - 1] is None:
                continue
            d = line_gt[k] - line_gt[k - 1]
            S["trans"]["normal" if d == 1 else "stall" if d == 0 else "one_jump" if d == 2 else "multi_jump" if d > 2 else "backward"] += 1
        # transition-level confidence and newline probability
        nl_steps = [k for k, t in enumerate(toks) if t == nl]
        skip_after_pred = set()
        for o_i, (o, p, r) in enumerate(ops):
            if o == "del" and o_i > 0 and ops[o_i - 1][1] is not None:
                skip_after_pred.add(ops[o_i - 1][1])
        for k, st in enumerate(nl_steps):
            kind = "skip" if k in skip_after_pred else "dup" if (k + 1) in dups else "normal"
            prev = rec[max(0, st - 10):st]
            if prev:
                S["conf"][kind].append((float(np.mean([r["p"] for r in prev])), float(np.mean([r["ent"] for r in prev]))))
            S["pnl"]["correct" if kind == "normal" else kind].append(rec[st]["p_nl"])
        # post-newline attention: after a newline closing a matched predicted line (ref line r), where do the
        # next 3 generated characters attend? (labels from GT boxes, post hoc)
        p2r = {p: r for o, p, r in ops if o == "match" and p is not None}
        for k, st in enumerate(nl_steps):
            if k not in p2r or st + 1 >= len(rec):
                continue
            r = p2r[k]
            att = torch.stack([rec[t]["att"] for t in range(st + 1, min(st + 4, len(rec)))]).mean(0)
            g = att_geometry(att, masks, Wp)[1]
            if r + 1 >= nb:
                continue
            S["post_nl"]["correct" if g == r + 1 else "jump" if g >= r + 2 else "same_or_back"] += 1
        # transition continuation by text alignment (primary structural measure)
        pmap = {p: (o, r) for o, p, r in ops if p is not None}
        for k in range(len(pred_lines) - 1):
            o, r = pmap.get(k, (None, None))
            if o != "match" or r is None or r + 1 >= nb:
                continue
            o2, r2 = pmap.get(k + 1, (None, None))
            if pred_lines[k + 1] == pred_lines[k] and len(pred_lines[k]) >= 4:
                kind = "duplicate"
            elif o2 == "match" and r2 == r + 1:
                kind = "correct"
            elif r2 is not None and r2 >= r + 2:
                kind = "skip"
            else:
                kind = "char_divergence"
            S["cont"][kind] += 1
        structural = bool(skips or extras or dups or len(pred_lines) != nb)
        if not structural:
            continue
        S["structural"] += 1
        bl[1] += 1
        S["skip_par"] += bool(skips)
        S["dup_par"] += bool(dups)
        S["extra_par"] += bool(extras)
        S["wrong_lc"] += len(pred_lines) != nb
        # ---- first failure classification
        cls, pi, ri = "I", None, None
        if first is None:                                  # only duplicates / count mismatch without ins/del
            cls = "E" if dups else "I"
            pi = dups[0] if dups else None
        else:
            o, pi, ri = first
            if o == "del":
                prev_p = next((p for oo, p, r in reversed(ops[:ops.index(first)]) if p is not None), None)
                prev_r = ri - 1
                # where did the GT line go? merged into the previous predicted line (newline omitted)?
                if ri == nb - 1 and (prev_p is None or prev_p == len(pred_lines) - 1):
                    cls = "H"                              # missing at the end: early termination
                elif prev_p is not None and prev_r >= 0 and \
                        Levenshtein.distance(pred_lines[prev_p], ref_lines[prev_r] + ref_lines[ri]) < \
                        Levenshtein.distance(pred_lines[prev_p], ref_lines[prev_r]):
                    cls = "A"                              # newline omitted: two GT lines in one predicted line
                    S["omission_skips"] += 1
                else:
                    # the newline was produced; did the previous line contain a recognition error near its end?
                    pre_err = prev_p is not None and prev_r >= 0 and \
                        Levenshtein.distance(pred_lines[prev_p][-10:], ref_lines[prev_r][-10:]) > 0
                    cls = "F" if pre_err else "C"
                    S["correct_nl_jump"] += not pre_err
                    pi = (prev_p + 1) if prev_p is not None else 0
            else:                                          # inserted predicted line
                prev = pred_lines[pi - 1] if pi > 0 else None
                ref_near = ref_lines[min(max(0, (ri or 0)), nb - 1)] if ri is not None else None
                if prev is not None and Levenshtein.distance(pred_lines[pi], prev) / max(1, len(prev)) < 0.5:
                    cls = "D" if pi in dups or pred_lines[pi] == prev else "E"
                elif prev is not None and len(pred_lines[pi]) < 0.5 * np.mean([len(l) for l in ref_lines]):
                    cls = "B"                              # newline too early: a line split in two
                else:
                    cls = "G"
        S["classes"][cls] = S["classes"].get(cls, 0) + 1
        fail_line = pi if pi is not None else (ri if ri is not None else 0)
        S["first_line_idx"].append(int(fail_line))
        # ---- failure window: greedy vs teacher-forced around the first failing predicted line
        if pi is not None and pi < len(spans):
            t0 = spans[pi][0]
            gt_prefix = enc_tok("\n".join(ref_lines[:ri])) + [nl] if ri else []
            tf_toks, tf_rec = decode(m, enc, min(cap, len(gt_prefix) + 15), nl, prefix=gt_prefix) if ri else ([], [])
            win = []
            for t in range(max(0, t0 - 5), min(len(rec), t0 + 15)):
                y, g, mass = att_geometry(rec[t]["att"], masks, Wp)
                win.append({"t": t, "tok": cs[toks[t]] if t < len(toks) else "<eot>", "p": rec[t]["p"], "p_nl": rec[t]["p_nl"],
                            "p_eos": rec[t]["p_eos"], "yhat": y, "gt_line": g})
            S["windows"].append({"class": cls, "first_line": int(fail_line)})
            traces.append({"i": i, "class": cls, "window": win})
            # ---- CF-D: first-step attention of the new line under the generated vs GT prefix
            if ri is not None and len(tf_rec) > len(gt_prefix):
                yg, gg, _ = att_geometry(rec[t0]["att"], masks, Wp)
                yt, gtl, _ = att_geometry(tf_rec[len(gt_prefix)]["att"], masks, Wp)
                S["cfD"].append({"gen_line": gg, "tf_line": gtl, "target": int(ri), "gen_y": yg, "tf_y": yt})
        # ---- counterfactuals: does the structural failure disappear?
        def fixed(tokens):
            pl = dec_tok(tokens).split("\n")
            o2, s2, e2, d2, f2 = structural_events(pl, ref_lines)
            return not (s2 or e2 or d2 or len(pl) != nb)
        rt = enc_tok(ref)
        k_err = next((k for k in range(min(len(toks), len(rt))) if toks[k] != rt[k]), min(len(toks), len(rt)))
        if k_err < len(rt):                                # CF-A: repair the first wrong token only
            ta, _ = decode(m, enc, cap, nl, force={k_err: rt[k_err]}, prefix=toks[:k_err])
            S["cf"]["A"][0] += fixed(ta); S["cf"]["A"][1] += 1
        if cls == "A" and ri is not None:                  # CF-B: insert the omitted newline where GT line ri starts
            pos = len(enc_tok("\n".join(ref_lines[:ri])))
            if pos <= len(toks):
                tb, _ = decode(m, enc, cap, nl, prefix=toks[:pos] + [nl])
                S["cf"]["B"][0] += fixed(tb); S["cf"]["B"][1] += 1
        elif cls in ("B",) and pi is not None and pi < len(spans):   # newline too early: remove it
            st = spans[pi][0] - 1
            if 0 <= st < len(toks) and toks[st] == nl:
                alt = next((i2 for i2, _ in rec[st]["top"] if i2 != nl), None)
                if alt is not None:
                    tb, _ = decode(m, enc, cap, nl, prefix=toks[:st] + [alt])
                    S["cf"]["B"][0] += fixed(tb); S["cf"]["B"][1] += 1
        if ri is not None and ri > 0:                       # CF-C: GT prefix up to the failing GT line, then free
            gp = enc_tok("\n".join(ref_lines[:ri])) + [nl]
            tc, _ = decode(m, enc, cap, nl, prefix=gp)
            S["cf"]["C"][0] += fixed(tc); S["cf"]["C"][1] += 1
    # ------------------------------------------------------------------------------------------------ summary
    n_s = max(1, S["structural"])
    tp, fp, fn = S["nl_tp"], S["nl_fp"], S["nl_fn"]
    prec, rec_ = tp / max(1, tp + fp), tp / max(1, tp + fn)
    cfd = S["cfD"]
    out = {
        "ckpt": os.path.relpath(os.path.abspath(a.ckpt), ROOT), "ckpt_sha256": sha256_file(a.ckpt), "split": a.split,
        "paragraphs": S["n"], "structural_failures": S["structural"], "skip": S["skip_par"], "duplicate": S["dup_par"],
        "extra": S["extra_par"], "wrong_line_count": S["wrong_lc"],
        "first_failure_classes": {k: {"n": v, "pct": v / n_s} for k, v in sorted(S["classes"].items())},
        "first_failure_line_index": {"median": float(np.median(S["first_line_idx"])) if S["first_line_idx"] else None,
                                     "hist": {str(k): int(v) for k, v in zip(*np.unique(S["first_line_idx"], return_counts=True))}},
        "failure_rate_by_paragraph_lines": {k: {"n": v[0], "fail": v[1], "rate": v[1] / max(1, v[0])} for k, v in S["by_len"].items()},
        "newline": {"precision": prec, "recall": rec_, "f1": 2 * prec * rec_ / max(1e-9, prec + rec_),
                    "omission_associated_skips": S["omission_skips"], "correct_newline_then_jump": S["correct_nl_jump"]},
        "counterfactual_recovery": {k: {"recovered": v[0], "n": v[1], "rate": v[0] / max(1, v[1])} for k, v in S["cf"].items()},
        "cfD": {"n": len(cfd), "gt_prefix_lands_on_target": float(np.mean([d["tf_line"] == d["target"] for d in cfd])) if cfd else None,
                "generated_prefix_lands_on_target": float(np.mean([d["gen_line"] == d["target"] for d in cfd])) if cfd else None,
                "mean_abs_row_shift": float(np.mean([abs(d["gen_y"] - d["tf_y"]) for d in cfd])) if cfd else None},
        "transition_continuation": {**S["cont"], "n": sum(S["cont"].values()),
                                    "correct_rate": S["cont"]["correct"] / max(1, sum(S["cont"].values()))},
        "transitions": S["trans"],
        "post_newline_attention": {**S["post_nl"], "n": sum(S["post_nl"].values()),
                                   "correct_rate": S["post_nl"]["correct"] / max(1, sum(S["post_nl"].values())),
                                   "jump_rate": S["post_nl"]["jump"] / max(1, sum(S["post_nl"].values()))},
        "preceding10_confidence": {k: {"n": len(v), "mean_p": float(np.mean([x[0] for x in v])) if v else None,
                                       "mean_entropy": float(np.mean([x[1] for x in v])) if v else None} for k, v in S["conf"].items()},
        "newline_probability": {k: {"n": len(v), "median": float(np.median(v)) if v else None,
                                    "p10": float(np.percentile(v, 10)) if v else None} for k, v in S["pnl"].items()},
    }
    print(json.dumps(out, indent=1))
    os.makedirs(os.path.join(ROOT, "experiments", "paragraph_recovery", "eval"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "experiments", "paragraph_recovery", "eval", f"freerun_{a.name}_{a.split}.json"), "w"), indent=1)
    os.makedirs(os.path.join(ROOT, "outputs", "arxiv_v1_reconstruction", "valid_preds"), exist_ok=True)
    json.dump(traces, open(os.path.join(ROOT, "outputs", "arxiv_v1_reconstruction", "valid_preds", f"freerun_{a.name}.json"), "w"),
              ensure_ascii=False)


if __name__ == "__main__":
    main()
