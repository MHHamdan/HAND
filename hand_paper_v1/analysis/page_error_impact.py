"""Text impact of page localisation errors (page_dev only; diagnostic).

For the baseline page system (PL0 localiser x3 @ 0.9, learned order with block separators, recognizer ensemble 4), every reference
line is classified against the predicted boxes: matched (IoU >= 0.5); fragment (>= 2 predicted boxes overlap it and
only it); shift (one box over it alone, IoU < 0.5); merge (a box overlapping it also overlaps another reference
line); miss (no overlapping box), recorded per region type. Counterfactual: repair only one class (replace the
involved predicted boxes by the reference boxes of the involved lines), rerun ordering + OCR + formatting, and take
the CER change as that class's text contribution.

    python -m hand_paper_v1.analysis.page_error_impact --name baseline_v1
"""
import argparse
import json
import os

import numpy as np
import torch
from PIL import Image

from hand_paper_v1.analysis.factorized_pipeline import crop
from hand_paper_v1.analysis.line_ensemble import ensemble_decode
from hand_paper_v1.datasets.read2016 import load_charset, pad_images, set_canvas
from hand_paper_v1.localizer.model import LineCoreNet, set_geometry
from hand_paper_v1.localizer.pages import page_items
from hand_paper_v1.localizer.reading_order import order as ro
from hand_paper_v1.localizer.train import evaluate, iou, predict
from hand_paper_v1.metrics.text import text_metrics
from hand_paper_v1.models.hand import HANDModel
from hand_paper_v1.training.provenance import ROOT

R = "outputs/arxiv_v1_reconstruction"
BASE_LOC = ["outputs/localizer/PL0_page_merged/best.pt", "outputs/localizer/PL0_page_merged_s1/best.pt",
            "outputs/localizer/PL0_page_merged_s2/best.pt"]
REC = [f"{R}/pt2b_final_line270k_s0/line_best.pt", f"{R}/pt2b_final_line270k_s1/line_best.pt",
       f"{R}/pt2b_ext360k_s1/line_best.pt", f"{R}/r2J_finalkv_s1/line_best.pt"]
if os.environ.get("HAND_RECOGNIZERS"):            # recognizer ensemble override (comma list), as page_factorized
    REC = [p.strip() for p in os.environ["HAND_RECOGNIZERS"].split(",") if p.strip()]


def overlaps(p, l):
    """predicted box p substantially covers reference line l (>= 60 % of its height, >= 15 % of its width)."""
    return (min(p["bottom"], l["bottom"]) - max(p["top"], l["top"]) >= 0.6 * (l["bottom"] - l["top"])
            and min(p["right"], l["right"]) - max(p["left"], l["left"]) >= 0.15 * (l["right"] - l["left"]))


def covers(p, l):
    """p covers l as a whole line (>= 60 % height and >= 50 % width): used to detect merges."""
    return (min(p["bottom"], l["bottom"]) - max(p["top"], l["top"]) >= 0.6 * (l["bottom"] - l["top"])
            and min(p["right"], l["right"]) - max(p["left"], l["left"]) >= 0.5 * (l["right"] - l["left"]))


def classify(pb, gt):
    """-> per GT line class and involved predicted indices."""
    ov = {j: [i for i, p in enumerate(pb) if overlaps(p, l)] for j, l in enumerate(gt)}
    cov = {i: [j for j, l in enumerate(gt) if covers(p, l)] for i, p in enumerate(pb)}
    out = []
    for j, l in enumerate(gt):
        ids = ov[j]
        best = max((iou(pb[i], l) for i in ids), default=0)
        if not ids:
            out.append(("miss", ids))
        elif any(len(cov[i]) >= 2 and j in cov[i] for i in ids):
            out.append(("merge", ids))
        elif best >= 0.5 and len(ids) == 1:
            out.append(("ok", ids))
        elif len(ids) >= 2:
            out.append(("fragment", ids))
        else:
            out.append(("shift", ids))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", default="page_dev", choices=["page_dev", "page_valid"])
    ap.add_argument("--localizer", default=",".join(BASE_LOC))
    ap.add_argument("--thr", type=float, default=0.9)
    ap.add_argument("--stitch", default=None, help="optional stitcher module:function applied to predicted boxes")
    ap.add_argument("--region-split", default=None, help="PL1 checkpoint: split PL0 boxes containing >= 2 PL1 boxes")
    ap.add_argument("--region-thr", type=float, default=0.9)
    ap.add_argument("--line-cap", default=None, help="D-038 'r_cap,margin' crop-dependent line decode cap")
    a = ap.parse_args()
    if a.line_cap:
        from hand_paper_v1.analysis.line_ensemble import set_line_cap
        set_line_cap(*(f(v) for f, v in zip((float, int), a.line_cap.split(","))))
    cs, dev = load_charset(), torch.device("cuda")
    models, cfg0 = [], None
    for p in REC:
        ck = torch.load(os.path.join(ROOT, p), map_location="cpu", weights_only=False)
        cfg0 = cfg0 or ck["config"]
        m = HANDModel(ck["config"], len(cs)).to(dev); m.load_state_dict(ck["model"]); m.eval(); models.append(m)
    set_canvas(cfg0)
    mean, std = np.array(cfg0["data"]["image_mean"], np.float32), np.array(cfg0["data"]["image_std"], np.float32)
    locs = []
    for lp in a.localizer.split(","):
        lck = torch.load(lp, map_location="cpu"); set_geometry(**lck.get("geometry", {}))
        n_ = LineCoreNet(n_out=lck.get("n_out", 1)).to(dev); n_.load_state_dict(lck["model"]); locs.append(n_)
    items = page_items(a.split)
    preds = predict(locs, items, dev, a.thr)
    if a.region_split:
        from hand_paper_v1.localizer.refine import split_with_region
        rck = torch.load(a.region_split, map_location="cpu"); set_geometry(**rck.get("geometry", {}))
        rn = LineCoreNet(n_out=rck.get("n_out", 1)).to(dev); rn.load_state_dict(rck["model"])
        rpred = predict(rn, items, dev, a.region_thr)
        preds = [split_with_region(p0, p1) for p0, p1 in zip(preds, rpred)]
    if a.stitch:
        import importlib
        mod, fn = a.stitch.split(":")
        st = getattr(importlib.import_module(mod), fn)
        preds = [st(pb, Image.open(it["image"]).size) for pb, it in zip(preds, items)]
    cache = {}

    def ocr_boxes(img, key, boxes):
        out, todo = [], []
        for b in boxes:
            k = (key, b["top"], b["bottom"], b["left"], b["right"])
            if k not in cache:
                todo.append((k, crop(img, b)))
        for s in range(0, len(todo), 32):
            ims = [torch.from_numpy((x.astype(np.float32) - mean) / std).permute(2, 0, 1) for _, x in todo[s:s + 32]]
            x, hw = pad_images(ims, "line")
            ids = ensemble_decode(models, [x.to(dev)] * len(models), hw, "line")
            for (k, _), t in zip(todo[s:s + 32], ids):
                cache[k] = "".join(cs[i] for i in t)
        return [cache[(key, b["top"], b["bottom"], b["left"], b["right"])] for b in boxes]

    def page_text(img, key, boxes):
        o, _ = ro([dict(b) for b in boxes], img.shape[1], img.shape[0])
        blocks = ro.last_blocks
        txt = ocr_boxes(img, key, o)
        s = ""
        for k, t in enumerate(txt):
            s += ("" if k == 0 else ("\n" if blocks[k] == blocks[k - 1] else "")) + t
        return s

    classes = ("fragment", "shift", "merge", "miss_page_number", "miss_annotation", "miss_body", "ok")
    texts = {c: [] for c in ("baseline",) + classes}
    G, frag_details, counts = [], [], {c: 0 for c in classes}
    for idx, (it, pb) in enumerate(zip(items, preds)):
        img = np.asarray(Image.open(it["image"]).convert("RGB"))
        gt = it["lines"]
        cl = classify(pb, gt)
        texts["baseline"].append(page_text(img, idx, pb))
        for c in classes:
            rep_pred, add_gt = set(), []
            for j, (k, ids) in enumerate(cl):
                kk = f"miss_{gt[j]['mode']}" if k == "miss" else k
                if kk == c:
                    rep_pred |= set(ids); add_gt.append(j)
            if kk is None:
                pass
            counts[c] += len(add_gt)
            if c == "merge":                           # repair a merge: every GT line the merged boxes cover
                cover = {j for j, l in enumerate(gt) for i in rep_pred if covers(pb[i], l)}
                add_gt = sorted(set(add_gt) | cover)
            boxes = [b for i, b in enumerate(pb) if i not in rep_pred] + [dict(gt[j]) for j in add_gt]
            texts[c].append(page_text(img, idx, boxes) if add_gt else texts["baseline"][-1])
        for j, (k, ids) in enumerate(cl):
            if k == "fragment":
                pieces = sorted([pb[i] for i in ids], key=lambda b: b["left"])
                l = gt[j]
                cov = sum(max(0, min(p["right"], l["right"]) - max(p["left"], l["left"])) for p in pieces) / max(1, l["right"] - l["left"])
                ptxt = ocr_boxes(img, idx, pieces)
                frag_details.append({"gt_len": len(l["text"]), "pieces": len(pieces), "coverage": round(cov, 3),
                                     "concat_cer": float(__import__("editdistance").eval("".join(ptxt).replace(" ", ""), l["text"].replace(" ", "")) / max(1, len(l["text"]))),
                                     "pieces_len": [len(t) for t in ptxt], "mode": l["mode"]})
        G.append(it["text"])
    base = text_metrics(texts["baseline"], G)
    from hand_paper_v1.localizer.train import match as _match
    geo = {"tp": 0, "gt": 0, "pred": 0, "count_ok": 0}
    for it, pb in zip(items, preds):
        mm = _match(pb, it["lines"]); geo["tp"] += len(mm); geo["gt"] += len(it["lines"]); geo["pred"] += len(pb)
        geo["count_ok"] += len(pb) == len(it["lines"])
    geo = {"precision": geo["tp"] / max(1, geo["pred"]), "recall": geo["tp"] / max(1, geo["gt"]),
           "count_ok": geo["count_ok"], "pred_lines": geo["pred"]}
    out = {"name": a.name, "localizer": a.localizer, "thr": a.thr, "recognizers": REC, "stitch": a.stitch, "region_split": a.region_split,
           "line_cap": a.line_cap,
           "geometry": geo, "pages": len(G),
           "baseline": {"cer": base["cer_dan"], "wer": base["wer_dan"]}, "counts": counts, "repair_gain_pp": {}}
    for c in classes:
        m = text_metrics(texts[c], G)
        out["repair_gain_pp"][c] = (base["cer_dan"] - m["cer_dan"]) * 100
    fd = frag_details
    out["fragments"] = {"n": len(fd), "pieces_hist": {str(k): sum(1 for f in fd if f["pieces"] == k) for k in sorted({f["pieces"] for f in fd})},
                        "median_gt_len": float(np.median([f["gt_len"] for f in fd])) if fd else None,
                        "full_coverage_share": float(np.mean([f["coverage"] >= 0.9 for f in fd])) if fd else None,
                        "median_concat_cer": float(np.median([f["concat_cer"] for f in fd])) if fd else None,
                        "by_mode": {md: sum(1 for f in fd if f["mode"] == md) for md in {f["mode"] for f in fd}}}
    import editdistance as _ed
    from hand.basic.metric_manager import format_string_for_cer as _f
    from hand_paper_v1.metrics.text import strip_layout as _sl
    per = []
    for k_, (pt, g) in enumerate(zip(texts["baseline"], G)):
        e = _ed.eval(_f(_sl(pt), None), _f(_sl(g), None)); n = len(_f(_sl(g), None))
        per.append({"page": items[k_]["name"], "cer": e / max(1, n), "edits": e, "lines": len(items[k_]["lines"]),
                    "pred_lines": len(preds[k_])})
    if not (a.region_split or a.stitch):
        ev, _ = evaluate(locs, items, dev, a.thr)
        out["localizer_eval"] = {k: ev[k] for k in ("recall", "precision", "f1", "count_acc", "taxonomy", "recall_by_mode",
                                                    "missed_by_mode")}
    out["worst_pages"] = sorted(per, key=lambda r: -r["edits"])[:8]
    out["edit_share_worst5"] = sum(r["edits"] for r in out["worst_pages"][:5]) / max(1, sum(r["edits"] for r in per))
    print(json.dumps(out, indent=1))
    os.makedirs(os.path.join(ROOT, "experiments", "paragraph_recovery", "eval"), exist_ok=True)
    json.dump({**out, "fragment_details": fd}, open(os.path.join(ROOT, "experiments", "paragraph_recovery", "eval", f"page_impact_{a.name}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
