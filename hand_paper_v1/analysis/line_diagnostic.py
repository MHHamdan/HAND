"""Validation-only error anatomy of a reconstructed HAND line checkpoint (and of the CTC encoder alone).

Never touches the test split. Output: experiments/arxiv_v1_reconstruction/diagnostics/<name>.json, and the
per-line validation predictions in outputs/arxiv_v1_reconstruction/valid_preds/<name>.json (input to
analysis.paired_bootstrap; git-ignored, because it contains READ 2016 transcriptions).

    CUDA_VISIBLE_DEVICES=0 flock /tmp/sparknet-gpu0.lock python -m hand_paper_v1.analysis.line_diagnostic \
        --hand outputs/arxiv_v1_reconstruction/curriculum_google103_s0/line_best.pt --name line_s0
"""
import argparse
import json
import os
from collections import Counter

import Levenshtein
import numpy as np
import torch

from hand_paper_v1.config import DEFAULT as DEFAULT_CFG, load_config
from hand_paper_v1.datasets.read2016 import READ2016Level, collate, load_charset
from hand_paper_v1.inference.decoder import greedy_decode
from hand_paper_v1.metrics.text import text_metrics
from hand_paper_v1.models.hand import HANDModel
from hand_paper_v1.training.ctc_pretrain import HANDCTCLineModel, ctc_greedy, ctc_output_text
from hand_paper_v1.training.provenance import ROOT, sha256_file
from hand_paper_v1.training.teacher_forcing import sampling_probability

PREDS = os.path.join(ROOT, "outputs", "arxiv_v1_reconstruction", "valid_preds")   # git-ignored: READ text


def anatomy(preds, gts):
    ops = Counter()
    space_ops = Counter()
    confusions = Counter()
    for p, g in zip(preds, gts):
        for op, i, j in Levenshtein.editops(p, g):            # transforms prediction into reference
            # replace: p[i] read where g[j] is right; delete: p[i] spurious (insertion by the model);
            # insert: g[j] missing in p (deletion by the model)
            kind = {"replace": "substitution", "delete": "insertion", "insert": "deletion"}[op]
            ops[kind] += 1
            chars = (p[i] if op != "insert" else "") + (g[j] if op != "delete" else "")
            if " " in chars:
                space_ops[kind] += 1
            if op == "replace":
                confusions[f"{g[j]}->{p[i]}"] += 1
    return ops, space_ops, confusions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hand", default=None)
    ap.add_argument("--ctc", default=None)
    ap.add_argument("--name", required=True)
    ap.add_argument("--cap", type=int, default=400)
    ap.add_argument("--canvas", type=int, nargs=2, default=None, metavar=("H", "W"),
                    help="decode on a fixed line canvas (D-028) instead of the run's own padding protocol")
    ap.add_argument("--config", default=None, help="D-048: config for a --ctc checkpoint (default READ 2016); a --hand "
                                                   "checkpoint carries its own")
    a = ap.parse_args()
    cfg, _ = load_config(*([a.config] if a.config else []))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.hand:
        ck = torch.load(a.hand, map_location="cpu", weights_only=False)
        cfg = ck.get("config", cfg)                      # the run's own config (assumption-study overrides)
    else:
        ck = torch.load(a.ctc, map_location="cpu", weights_only=False)
        run_cfg = os.path.join(os.path.dirname(a.ctc), "config.json")
        if os.path.exists(run_cfg):                      # the run's own overrides (e.g. encoder widths)
            rc = json.load(open(run_cfg))
            cfg, _ = load_config(rc.get("args", {}).get("config") or a.config or DEFAULT_CFG, overrides=rc.get("overrides"))
    cs = load_charset(cfg)                               # the run's corpus
    from hand_paper_v1.datasets.read2016 import set_canvas
    if a.canvas:
        cfg = {**cfg, "data": {**cfg["data"], "canvas": {"line": list(a.canvas)}}}
    set_canvas(cfg)                                      # the run's canvas, legacy batch-max if none
    va = READ2016Level("line", "valid", cfg, cs)         # built from the run's config (line geometry)
    loader = torch.utils.data.DataLoader(va, batch_size=64, shuffle=False, num_workers=8,
                                         collate_fn=lambda b: collate(b, len(cs)))
    preds, gts, capped = [], [], 0
    out = {"split": "valid", "n": len(va)}
    if a.hand:
        m = HANDModel(cfg, len(cs)).to(dev)
        m.load_state_dict(ck["model"])
        out.update({"checkpoint": os.path.relpath(a.hand, ROOT), "checkpoint_sha256": sha256_file(a.hand),
                    "checkpoint_step": ck.get("step")})
        for b in loader:
            ids, _ = greedy_decode(m, b["images"].to(dev), b["image_hw"], "line", a.cap)
            capped += sum(len(x) >= a.cap for x in ids)
            preds += ["".join(cs[i] for i in x) for x in ids]
            gts += b["texts"]
        step = ck.get("step") or 0
        out["scheduled_sampling_eps_at_checkpoint"] = sampling_probability(
            step, cfg["teacher_forcing"]["scheduled_sampling_schedule"], cfg["teacher_forcing"]["scheduled_sampling_k"],
            cfg["teacher_forcing"]["scheduled_sampling_max"])
        out["token_corruption_p"] = cfg["teacher_forcing"]["token_corruption_p"]
    else:
        m = HANDCTCLineModel(cfg, len(cs)).to(dev)
        m.load_state_dict(ck["model"])
        out.update({"checkpoint": os.path.relpath(a.ctc, ROOT), "checkpoint_sha256": sha256_file(a.ctc)})
        m.eval()
        with torch.no_grad():
            for b in loader:
                lg, lens = m(b["images"].to(dev), b["image_hw"])
                preds += [ctc_output_text("".join(cs[i] for i in x), cfg)                # logical order
                          for x in ctc_greedy(lg.float().cpu(), lens, m.blank)]
                gts += b["texts"]
    if a.hand:   # training-split CER on 1,000 real lines (every 8th), no augmentation: generalisation gap
        tr = READ2016Level("line", "train", cfg, cs)
        idx = list(range(0, len(tr), 8))[:1000]
        tp, tg = [], []
        for k in range(0, len(idx), 64):
            b = collate([tr[i] for i in idx[k:k + 64]], len(cs))
            ids, _ = greedy_decode(m, b["images"].to(dev), b["image_hw"], "line", a.cap)
            tp += ["".join(cs[i] for i in x) for x in ids]
            tg += b["texts"]
        tm = text_metrics(tp, tg)
        out.update({"train_cer_dan": tm["cer_dan"], "train_wer_dan": tm["wer_dan"], "train_lines": len(idx)})
    met = text_metrics(preds, gts)
    ops, space_ops, conf = anatomy(preds, gts)
    total = sum(ops.values())
    out.update({
        "cer_dan": met["cer_dan"], "cer_raw": met["cer_raw"], "wer_dan": met["wer_dan"],
        "char_edits": met["raw_char_edits"], "chars": met["raw_chars"],
        "edit_ops": dict(ops), "edit_ops_share": {k: v / max(1, total) for k, v in ops.items()},
        "edit_ops_involving_space": dict(space_ops),
        "top_substitutions_ref_to_pred": conf.most_common(25),
        "generalisation_gap_cer": (out.get("train_cer_dan") is not None and met["cer_dan"] - out["train_cer_dan"]) or None,
        "mean_pred_len": float(np.mean([len(p) for p in preds])), "mean_ref_len": float(np.mean([len(g) for g in gts])),
        "eos_success_rate": 1 - capped / len(preds) if a.hand else None, "fraction_hitting_cap": capped / len(preds),
        "exact_line_rate": float(np.mean([p == g for p, g in zip(preds, gts)])),
        "per_line_cer_p50_p90_p99": np.percentile([Levenshtein.distance(p, g) / max(1, len(g))
                                                   for p, g in zip(preds, gts)], [50, 90, 99]).tolist(),
        "length_ratio_p5_p50_p95": np.percentile([len(p) / max(1, len(g)) for p, g in zip(preds, gts)], [5, 50, 95]).tolist(),
        "layout_tokens_in_predictions": sum(sum(c in "ⓟⓝⓢⓐⓑⓅⓃⓈⒶⒷ" for c in p) for p in preds),
    })
    d = os.path.join(ROOT, "experiments", "arxiv_v1_reconstruction", "diagnostics")
    os.makedirs(d, exist_ok=True)
    json.dump(out, open(os.path.join(d, f"{a.name}.json"), "w"), indent=1, ensure_ascii=False)
    os.makedirs(PREDS, exist_ok=True)
    json.dump({"checkpoint_sha256": out["checkpoint_sha256"], "names": [it["name"] for it in va.items],
               "scans": [os.path.basename(it["scan_path"]) if "scan_path" in it else it.get("document")
                         for it in va.items], "gts": gts, "preds": preds,
               "examples_worst": sorted(([Levenshtein.distance(p, g), g, p] for p, g in zip(preds, gts)),
                                        reverse=True)[:8]},
              open(os.path.join(PREDS, f"{a.name}.json"), "w"), ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k != "top_substitutions_ref_to_pred"},
                     indent=1, ensure_ascii=False))
    print("top substitutions:", conf.most_common(12))


if __name__ == "__main__":
    main()
