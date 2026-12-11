"""Single-page zero-tuning diagnostic of the fixed factorised system. Nothing is tuned:
localiser ensemble, threshold 0.8, crop rule, top-to-bottom order and recognizer ensemble are exactly the paragraph
configuration.

Modes:
  A  GT line boxes in the reference's region order (page number, then per section annotations then body), joined
     with the reference's own separators (newline within a region, nothing across regions)  -> recognition floor
  B  predicted boxes placed in reference order via IoU matching (diagnostic only); unmatched predicted boxes keep
     their vertical position among the matched ones                                          -> isolates ordering
  C  predicted boxes, top-to-bottom, newline-joined                                           -> deployable
Metrics: (1) official DAN-format CER / WER (layout tokens removed, as in the paper's metric); (2) structure-neutral
CER / WER, where every layout token of the reference becomes a newline (the factorised system predicts no layout
tokens, so region boundaries cost one inserted newline each under (1)).

    python -m hand_paper_v1.analysis.page_factorized --split valid --name page_frozen
"""
import argparse
import json
import os
import pickle
import re

import editdistance
import numpy as np
import torch
from PIL import Image

from hand.basic.metric_manager import format_string_for_cer
from hand_paper_v1.analysis.factorized_pipeline import crop
from hand_paper_v1.analysis.freerun_diagnosis import align_lines
from hand_paper_v1.analysis.line_ensemble import ensemble_decode
from hand_paper_v1.datasets.read2016 import FORMATTED, LAYOUT_BEGIN, LAYOUT_END, SETS, load_charset, pad_images, set_canvas
from hand_paper_v1.localizer.model import LineCoreNet, set_geometry
from hand_paper_v1.localizer.train import match, predict
from hand_paper_v1.metrics.text import text_metrics
from hand_paper_v1.models.hand import HANDModel
from hand_paper_v1.datasets.read2016 import INTERNAL_SPLIT_DIR
from hand_paper_v1.training.provenance import ROOT, sha256_file

R = "outputs/arxiv_v1_reconstruction"
FROZEN_LOC = ["outputs/localizer/loc_v2_fullres/best.pt", "outputs/localizer/loc_v2_fullres_s1/best.pt",
              "outputs/localizer/loc_v2_fullres_s2/best.pt"]
FROZEN_REC = [f"{R}/pt2b_final_line270k_s0/line_best.pt", f"{R}/pt2b_final_line270k_s1/line_best.pt",
              f"{R}/pt2b_ext360k_s1/line_best.pt", f"{R}/r2J_finalkv_s1/line_best.pt"]
if os.environ.get("HAND_RECOGNIZERS"):            # recognizer ensemble override (comma list); PAGE_RECOVERY_V2 otherwise
    FROZEN_REC = [p.strip() for p in os.environ["HAND_RECOGNIZERS"].split(",") if p.strip()]
FROZEN_THR = 0.8
TOK = LAYOUT_BEGIN + LAYOUT_END


def ref_lines(text):
    """Reference text -> ordered list of (line text, region index) following the transcription order."""
    out, cur, region = [], [], 0
    for ch in text:
        if ch in TOK or ch == "\n":
            if cur:
                out.append(("".join(cur), region))
                cur = []
            if ch in TOK:
                region += 1
        else:
            cur.append(ch)
    if cur:
        out.append(("".join(cur), region))
    return out


def neutral(s):
    return re.sub("[" + TOK + "]", "\n", s)


def metrics(P, G):
    m1 = text_metrics(P, G)
    m2 = text_metrics(P, [neutral(g) for g in G])
    return {"cer": m1["cer_dan"], "wer": m1["wer_dan"], "cer_neutral": m2["cer_dan"], "wer_neutral": m2["wer_dan"]}


def sdi(P, G):
    import Levenshtein
    S = D = I = N = 0
    for p, g in zip(P, G):
        fp, fg = format_string_for_cer(neutral(p), None), format_string_for_cer(neutral(g), None)
        N += len(fg)
        for op in Levenshtein.editops(fp, fg):
            S += op[0] == "replace"; D += op[0] == "insert"; I += op[0] == "delete"
    return {"S": S, "D": D, "I": I, "N": N}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="valid", choices=["valid", "dev_pages", "test"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--localizer", default=None, help="comma list overriding the frozen localiser ensemble (dev only)")
    ap.add_argument("--thr", type=float, default=None)
    ap.add_argument("--order", default="ytb", choices=["ytb", "learned", "learned_blocks"],
                    help="ytb = frozen top-to-bottom rule; learned = localizer/reading_order.py (train-page fitted)")
    ap.add_argument("--line-cap", default=None, help="D-038 'r_cap,margin' crop-dependent line decode cap (off by default)")
    ap.add_argument("--layout-stream", action="store_true",
                    help="D-042: also emit layout-token predictions (needs --order learned_blocks) and score LOER / mAP-CER")
    ap.add_argument("--layout-rule", default="frozen",
                    help="D-043 section-structure rule of the layout stream (analysis/layout_stream.relayout); text unaffected")
    a = ap.parse_args()
    assert not a.layout_stream or a.order == "learned_blocks", "--layout-stream needs --order learned_blocks"
    ensemble_decode.want_scores = a.layout_stream
    from hand_paper_v1.analysis.line_ensemble import set_line_cap
    if a.line_cap:
        set_line_cap(*(f(v) for f, v in zip((float, int), a.line_cap.split(","))))
    cap_stats = {"activations": 0, "global_400_hits": 0, "max_out_len": 0, "crops": 0}
    loc_paths = a.localizer.split(",") if a.localizer else FROZEN_LOC
    thr = FROZEN_THR if a.thr is None else a.thr
    cs, dev = load_charset(), torch.device("cuda")
    models, cfg0 = [], None
    for p in FROZEN_REC:
        ck = torch.load(os.path.join(ROOT, p), map_location="cpu", weights_only=False)
        cfg0 = cfg0 or ck["config"]
        m = HANDModel(ck["config"], len(cs)).to(dev); m.load_state_dict(ck["model"]); m.eval(); models.append(m)
    set_canvas(cfg0)
    mean, std = np.array(cfg0["data"]["image_mean"], np.float32), np.array(cfg0["data"]["image_std"], np.float32)
    locs = []
    for lp in loc_paths:
        lck = torch.load(os.path.join(ROOT, lp), map_location="cpu")
        set_geometry(**lck.get("geometry", {}))
        n_ = LineCoreNet(n_out=lck.get("n_out", 1)).to(dev); n_.load_state_dict(lck["model"]); locs.append(n_)
    gt_all = pickle.load(open(os.path.join(FORMATTED, SETS["single_page"], "labels.pkl"), "rb"))["ground_truth"]
    from hand_paper_v1.analysis.final_test import require_final_test
    require_final_test(a.split, "single_page")
    if a.split in ("valid", "test"):
        names = sorted(gt_all[a.split], key=lambda n: int(n.split("_")[1].split(".")[0]))
        base = a.split
    else:                                              # train pages of the dev_document scans (Seite0320-0354)
        p2s = json.load(open(os.path.join(INTERNAL_SPLIT_DIR, "paragraph_internal_dev_document_holdout.json")))
        held = set(p2s["held_out_scans"])
        from hand_paper_v1.config import load_config
        from hand_paper_v1.datasets.read2016 import READ2016Level
        cfg, _ = load_config()
        lines = READ2016Level("line", "train", cfg, cs)
        held_texts = {}
        for it in lines.items:
            if os.path.basename(it["scan_path"]) in held:
                held_texts.setdefault(it["text"], os.path.basename(it["scan_path"]))
        names = []
        for n, v in gt_all["train"].items():
            ls = [l["text"] for p in v["pages"][0]["paragraphs"] for l in p["lines"]]
            if ls and sum(t in held_texts for t in ls) / len(ls) > 0.8:
                names.append(n)
        names = sorted(names, key=lambda n: int(n.split("_")[1].split(".")[0]))
        base = "train"
    items = [{"name": n, "image": os.path.join(FORMATTED, SETS["single_page"], base, n), "text": gt_all[base][n]["text"],
              "lines": [l for p in gt_all[base][n]["pages"][0]["paragraphs"] for l in p["lines"]]} for n in names]
    preds = predict(locs, items, dev, thr)

    def ocr(arrs):
        out = []
        for k in range(0, len(arrs), 32):
            ims = [torch.from_numpy((x.astype(np.float32) - mean) / std).permute(2, 0, 1) for x in arrs[k:k + 32]]
            if not ims:
                continue
            x, hw = pad_images(ims, "line")
            x = x.to(dev)
            ids = ensemble_decode(models, [x] * len(models), hw, "line")
            out += ["".join(cs[t] for t in s) for s in ids]
            if a.layout_stream:
                ocr.scores += ensemble_decode.last_scores
            cap_stats["crops"] += len(ids)
            cap_stats["max_out_len"] = max([cap_stats["max_out_len"]] + [len(s) for s in ids])
            cap_stats["global_400_hits"] += sum(len(s) >= 400 for s in ids)
            cap_stats["activations"] += sum(h and len(s) < 400 for h, s in zip(ensemble_decode.hit_cap, ids))
        return out

    ocr.scores = []
    LA, LC, SA, SC, CACHE = [], [], [], [], []                     # layout streams (oracle A, deployable C) + confidences
    A, B, C, G = [], [], [], []
    loc = {"tp": 0, "gt": 0, "pred": 0, "count_ok": 0}
    inversions, nlines = 0, []
    text_err = {"missing_lines": 0, "extra_lines": 0, "chars_deleted": 0, "chars_inserted": 0}
    for it, pb in zip(items, preds):
        img = np.asarray(Image.open(it["image"]).convert("RGB"))
        rl = ref_lines(it["text"])
        # GT order index of every GT box (by text; duplicates consumed in order)
        pool = {}
        for k, (t, r) in enumerate(rl):
            pool.setdefault(t, []).append(k)
        order = []
        for l in it["lines"]:
            order.append(pool[l["text"]].pop(0) if pool.get(l["text"]) else 10 ** 6)
        gidx = sorted(range(len(it["lines"])), key=lambda j: order[j])
        ocr.scores = []
        a_txt = ocr([crop(img, it["lines"][j]) for j in gidx])
        if a.layout_stream:
            from hand_paper_v1.analysis.layout_stream import oracle_stream
            by_ref, sc_ref = [None] * len(rl), [None] * len(rl)
            for t, sc_, j in zip(a_txt, ocr.scores, gidx):
                if order[j] < len(rl):
                    by_ref[order[j]], sc_ref[order[j]] = t, sc_
            la, sa = oracle_stream(it["text"], by_ref, sc_ref)
            LA.append(la); SA.append(sa)
        # A: reference separators (newline within a region, nothing across regions)
        regs = [rl[order[j]][1] if order[j] < len(rl) else -1 for j in gidx]
        sA = ""
        for k, (t, r) in enumerate(zip(a_txt, regs)):
            sA += ("" if k == 0 else ("\n" if regs[k - 1] == r else "")) + t
        blocks = None
        if a.order.startswith("learned"):
            from hand_paper_v1.localizer.reading_order import order as ro
            pb_raw = list(pb)                             # localiser order (cache / relayout input)
            pb, _ = ro(pb, img.shape[1], img.shape[0])
            if a.order == "learned_blocks":
                blocks = ro.last_blocks
                layout = ro.last_layout if pb else []
        ocr.scores = []
        c_txt = ocr([crop(img, b) for b in pb])
        if a.layout_stream:
            from hand_paper_v1.analysis.layout_stream import serialize, strip_tokens
            pos = {id(b): k for k, b in enumerate(pb)}
            raw = [pos[id(b)] for b in pb_raw]
            cache = {"W": img.shape[1], "H": img.shape[0], "texts": [c_txt[k] for k in raw],
                     "scores": [ocr.scores[k] for k in raw] if ocr.scores else None,
                     "boxes": [{q: float(b[q]) for q in ("top", "bottom", "left", "right")} for b in pb_raw]}
            CACHE.append(cache)
            if a.layout_rule == "frozen":
                lc, sc_ = serialize(c_txt, layout, blocks if pb else [], ocr.scores)
            else:
                from hand_paper_v1.analysis.layout_stream import relayout
                rt, rs, rl_, rb = relayout(cache["boxes"], cache["texts"], cache["scores"], cache["W"], cache["H"], a.layout_rule)
                lc, sc_ = serialize(rt, rl_, rb, rs)
            LC.append(lc); SC.append(sc_)
        mt = match(pb, it["lines"])
        loc["tp"] += len(mt); loc["gt"] += len(it["lines"]); loc["pred"] += len(pb); loc["count_ok"] += len(pb) == len(it["lines"])
        # B: predicted boxes ordered by their matched GT order; unmatched keep vertical position among matched ones
        key = {}
        for i, j, _ in mt:
            key[i] = order[j]
        last = -1
        bkeys = []
        for i in range(len(pb)):
            if i in key:
                last = key[i]
                bkeys.append((key[i], 0, i))
            else:
                bkeys.append((last, 1, i))
        bo = [i for _, _, i in sorted(bkeys)]
        if blocks is not None:                          # reference convention: no separator across regions
            sC = ""
            for k, t in enumerate(c_txt):
                sC += ("" if k == 0 else ("\n" if blocks[k] == blocks[k - 1] else "")) + t
        else:
            sC = "\n".join(c_txt)
        A.append(sA); B.append("\n".join(c_txt[i] for i in bo)); C.append(sC); G.append(it["text"])
        ops = align_lines(c_txt, [t for t, _ in rl])
        cl, rtx = c_txt, [t for t, _ in rl]
        for o, p_, r_ in ops:
            if o == "del":
                text_err["missing_lines"] += 1; text_err["chars_deleted"] += len(rtx[r_])
            elif o == "ins":
                text_err["extra_lines"] += 1; text_err["chars_inserted"] += len(cl[p_])
        rs = [r for o, p, r in ops if o in ("match", "sub")]
        inversions += sum(1 for x, y in zip(rs, rs[1:]) if y < x)
        nlines.append(len(it["lines"]))
    nl = np.array(nlines)
    out = {"split": a.split, "pages": len(items), "gt_lines": int(nl.sum()), "pred_lines": loc["pred"],
           "frozen": {"localizers": loc_paths, "thr": thr, "recognizers": FROZEN_REC, "order": a.order},
           "localizer": {"precision": loc["tp"] / max(1, loc["pred"]), "recall": loc["tp"] / max(1, loc["gt"]),
                         "exact_line_count": loc["count_ok"] / len(items), "missed": loc["gt"] - loc["tp"],
                         "extra": loc["pred"] - loc["tp"]},
           "ordering_inversions_C": inversions, "text_level": text_err,
           "A_gt_boxes": metrics(A, G), "B_pred_boxes_ref_order": metrics(B, G), "C_deployable": metrics(C, G),
           "C_sdi_neutral": sdi(C, G), "A_sdi_neutral": sdi(A, G), "line_cap": a.line_cap, "line_cap_stats": cap_stats}
    if a.layout_stream:
        from hand_paper_v1.analysis.layout_stream import strip_tokens
        from hand_paper_v1.metrics.layout import layout_metrics
        if a.layout_rule == "frozen":
            assert [strip_tokens(x) for x in LC] == C, "layout stream must strip to the frozen text prediction"
        out["layout"] = {"note": "D-042/D-043; confidences = ensemble mean softmax prob of the emitted symbol",
                         "rule": a.layout_rule,
                         "C_deployable": layout_metrics(LC, G, SC), "C_deployable_scores_1": layout_metrics(LC, G, None),
                         "A_oracle_gt_structure": layout_metrics(LA, G, SA),
                         "C_text_from_stream": metrics([strip_tokens(x) for x in LC], G)}
    f0 = lambda s: format_string_for_cer(neutral(s), None)
    out["per_page_C"] = [{"page": it["name"], "edits": editdistance.eval(f0(c), f0(g)), "ref_chars": len(f0(g)),
                          "cer": editdistance.eval(f0(c), f0(g)) / max(1, len(f0(g))), "gt_lines": len(it["lines"])}
                         for it, c, g in zip(items, C, G)]
    L = out["localizer"]
    L["f1"] = 2 * L["precision"] * L["recall"] / max(1e-9, L["precision"] + L["recall"])
    f = lambda s: format_string_for_cer(neutral(s), None)
    out["C_cer_neutral_by_page_lines"] = {}
    for name, lo, hi in [("<=15", 0, 15), ("16-25", 16, 25), ("26-35", 26, 35), (">35", 36, 999)]:
        idx = [i for i in range(len(G)) if lo <= nl[i] <= hi]
        if idx:
            out["C_cer_neutral_by_page_lines"][name] = {"n": len(idx), "cer": sum(editdistance.eval(f(C[i]), f(G[i])) for i in idx)
                                                        / max(1, sum(len(f(G[i])) for i in idx))}
    print(json.dumps(out, indent=1))
    os.makedirs(os.path.join(ROOT, "experiments", "paragraph_recovery", "eval"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "experiments", "paragraph_recovery", "eval", f"{a.name}_{a.split}.json"), "w"), indent=1)
    json.dump({"gts": G, "A": A, "B": B, "C": C}, open(os.path.join(ROOT, R, "valid_preds", f"{a.name}_{a.split}.json"), "w"),
              ensure_ascii=False)
    if a.layout_stream:
        json.dump({"gts": G, "C_layout": LC, "C_scores": SC, "A_layout": LA, "A_scores": SA, "rule": a.layout_rule,
                   "C_cache": CACHE},
                  open(os.path.join(ROOT, R, "valid_preds", f"{a.name}_{a.split}_layout.json"), "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
