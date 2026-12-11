"""Factorised paragraph recognition.

paragraph image -> line-core localiser (no boxes at inference) -> ordered line crops (rows [top, bottom], cols
[left, right + 24]) -> line recognizer, each line decoded INDEPENDENTLY (no state carried between lines) ->
newline-joined paragraph text.

Decomposition (GT used only in the diagnostic modes A and B):
  A GT boxes + GT order -> recognition floor
  B predicted boxes matched to GT (IoU >= 0.5), placed in GT order; unmatched GT lines count as missing
  C fully predicted boxes and order -> the deployable system

    python -m hand_paper_v1.analysis.factorized_pipeline --localizer outputs/localizer/loc_v1/best.pt \
        --line-ckpts LINE.pt [LINE2.pt...] --split dev_document --name fz_v1

Corpus: taken from the line checkpoints' own config (`data.dataset`; absent = READ 2016, behaviour unchanged):
paragraph items + GT line boxes, internal splits, recognizer charset, line canvas and image mean / std all follow it.
Crop margin right of the box = the recognizer's training crop rule: READ 24 px (unchanged), other corpora their
config's `data.line_crop_margin` (RIMES_2011: null -> 0; its line images are the paragraph boxes cut exactly).
Reading order is top-to-bottom for every corpus (localiser decode order; RIMES paragraphs are one text block).
"""
import argparse
import json
import os

import editdistance
import numpy as np
import torch
from PIL import Image

from hand.basic.metric_manager import format_string_for_cer
from hand_paper_v1.analysis.line_ensemble import ensemble_decode
from hand_paper_v1.datasets import corpora
from hand_paper_v1.datasets.read2016 import READ2016Level, load_charset, pad_images, set_canvas
from hand_paper_v1.localizer.model import LineCoreNet
from hand_paper_v1.localizer.train import match, predict
from hand_paper_v1.metrics.text import strip_layout, text_metrics
from hand_paper_v1.models.hand import HANDModel
from hand_paper_v1.training.provenance import ROOT, sha256_file

MARGIN_RIGHT = 24       # READ 2016; other corpora: crop_margin(cfg)


def crop_margin(cfg):
    if corpora.dataset_of(cfg) == corpora.DEFAULT_DATASET:
        return MARGIN_RIGHT
    return int((cfg["data"].get("line_crop_margin") or {}).get("right", 0))


def crop(img, b, margin_right=MARGIN_RIGHT):
    H, W = img.shape[:2]
    t0, t1 = max(0, int(b["top"])), min(H, max(int(b["bottom"]), int(b["top"]) + 2))
    c0, c1 = max(0, int(b["left"])), min(W, max(int(b["right"]) + margin_right, int(b["left"]) + 2))
    return img[t0:t1, c0:c1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--localizer", required=True)
    ap.add_argument("--line-ckpts", nargs="+", required=True)
    ap.add_argument("--split", default="dev_document", choices=["dev_document", "valid", "test"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--thr", type=float, default=0.5)
    a = ap.parse_args()
    dev = torch.device("cuda")
    models, cfg0, cs = [], None, None
    for p in a.line_ckpts:
        ck = torch.load(os.path.join(ROOT, p), map_location="cpu", weights_only=False)
        cfg0 = cfg0 or ck["config"]
        assert corpora.dataset_of(ck["config"]) == corpora.dataset_of(cfg0), "line checkpoints of different corpora"
        cs = cs or load_charset(cfg0)
        m = HANDModel(ck["config"], len(cs)).to(dev)
        m.load_state_dict(ck["model"])
        m.eval()
        models.append(m)
    set_canvas(cfg0)
    dataset, margin = corpora.dataset_of(cfg0), crop_margin(cfg0)
    mean, std = np.array(cfg0["data"]["image_mean"], np.float32), np.array(cfg0["data"]["image_std"], np.float32)
    from hand_paper_v1.localizer.model import set_geometry
    loc = []
    for lp in a.localizer.split(","):                 # comma-separated list = localiser ensemble (same geometry)
        lck = torch.load(lp, map_location="cpu")
        assert lck.get("dataset", corpora.DEFAULT_DATASET) == dataset, f"localiser {lp} trained on another corpus"
        set_geometry(**lck.get("geometry", {}))
        n_ = LineCoreNet(n_out=lck.get("n_out", 1)).to(dev)
        n_.load_state_dict(lck["model"])
        loc.append(n_)
    from hand_paper_v1.analysis.final_test import require_final_test
    require_final_test(a.split, "paragraph")
    items = READ2016Level("paragraph", a.split, cfg0, cs).items      # corpus = the recognizer's
    pred_boxes = predict(loc, items, dev, a.thr)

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
        return out

    modes = {"A_gt_boxes": [], "B_pred_boxes_gt_order": [], "C_full_system": []}
    G = [it["text"] for it in items]
    struct = {"missed": 0, "extra": 0, "count_ok": 0}
    for it, pb in zip(items, pred_boxes):
        img = np.asarray(Image.open(it["image"]).convert("RGB"))
        gt = it["lines"]
        a_txt = ocr([crop(img, l, margin) for l in gt])
        c_txt = ocr([crop(img, b, margin) for b in pb])
        mt = {j: i for i, j, _ in match(pb, gt)}
        b_txt = [c_txt[mt[j]] if j in mt else "" for j in range(len(gt))]
        modes["A_gt_boxes"].append("\n".join(a_txt))
        modes["B_pred_boxes_gt_order"].append("\n".join(b_txt))
        modes["C_full_system"].append("\n".join(c_txt))
        struct["missed"] += len(gt) - len(mt); struct["extra"] += len(pb) - len(mt); struct["count_ok"] += len(pb) == len(gt)
    f = lambda s: format_string_for_cer(strip_layout(s), None)
    nl = np.array([g.count("\n") + 1 for g in G])
    n_gt = sum(len(it["lines"]) for it in items)                 # line matching at IoU >= 0.5 (localizer.train.match)
    tp = n_gt - struct["missed"]
    rec, prec = tp / max(1, n_gt), tp / max(1, tp + struct["extra"])
    det = {"recall": rec, "precision": prec, "f1": 2 * rec * prec / max(1e-9, rec + prec), "iou": 0.5,
           "gt_lines": n_gt, "count_acc": struct["count_ok"] / len(items)}
    out = {"dataset": dataset, "crop_margin_right": margin, "thr": a.thr, "detection": det, "split": a.split, "localizer": a.localizer, "localizer_sha256": [sha256_file(p) for p in a.localizer.split(",")],
           "line_ckpts": a.line_ckpts, "paragraphs": len(G), "lines": int(nl.sum()), "structure": struct, "modes": {}}
    for k, P in modes.items():
        met = text_metrics(P, G)
        bl = {}
        for name, s in {"1": nl == 1, "2": nl == 2, "3-5": (nl >= 3) & (nl <= 5), "6-10": (nl >= 6) & (nl <= 10), ">10": nl > 10}.items():
            idx = np.where(s)[0]
            if len(idx):
                bl[name] = sum(editdistance.eval(f(P[i]), f(G[i])) for i in idx) / max(1, sum(len(f(G[i])) for i in idx))
        out["modes"][k] = {"cer": met["cer_dan"], "wer": met["wer_dan"], "cer_by_lines": bl}
        print(k, json.dumps(out["modes"][k]), flush=True)
    print("structure", struct, "detection", det)
    os.makedirs(os.path.join(ROOT, "experiments", "paragraph_recovery", "eval"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "experiments", "paragraph_recovery", "eval", f"{a.name}_{a.split}.json"), "w"), indent=1)
    os.makedirs(os.path.join(ROOT, "outputs", "arxiv_v1_reconstruction", "valid_preds"), exist_ok=True)
    json.dump({"gts": G, **modes}, open(os.path.join(ROOT, "outputs", "arxiv_v1_reconstruction", "valid_preds",
                                                     f"{a.name}_{a.split}.json"), "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
