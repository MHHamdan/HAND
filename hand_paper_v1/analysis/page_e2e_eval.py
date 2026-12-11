"""End-to-end HAND page checkpoint on a non-test page split: CER/WER and LOER/mAP-CER (raw and DAN-repaired) from the
model's own layout tokens. Never reads a test split. Predictions go to the git-ignored outputs/ tree.

    python -m hand_paper_v1.analysis.page_e2e_eval --ckpt <single_page_best.pt> --split dev_document --name <name>
"""
import argparse
import json
import os

import torch

from hand_paper_v1.datasets.read2016 import READ2016Level, collate, load_charset, set_canvas
from hand_paper_v1.inference.decoder import set_length_cap
from hand_paper_v1.training.provenance import ROOT, sha256_file
from hand_paper_v1.training.trainer import HANDTrainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="dev_document", choices=["dev_document", "valid"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--max-tokens", type=int, default=3000)
    a = ap.parse_args()
    cs, dev = load_charset(), torch.device("cuda")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    set_canvas(cfg)
    set_length_cap(cfg, cs)
    tr = HANDTrainer(cfg, cs, dev)
    tr.model.load_state_dict(ck["model"])
    ds = READ2016Level("single_page", a.split, cfg, cs)
    dl = torch.utils.data.DataLoader(ds, batch_size=2, shuffle=False, num_workers=4, collate_fn=lambda b: collate(b, len(cs)))
    res, preds = tr.evaluate(dl, a.max_tokens)
    out = {"ckpt": a.ckpt, "ckpt_sha256": sha256_file(a.ckpt), "step": ck.get("step"), "split": a.split,
           **{k: v for k, v in res.items() if isinstance(v, (int, float)) or v is None}}
    os.makedirs(os.path.join(ROOT, "experiments", "paragraph_recovery", "eval"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "experiments", "paragraph_recovery", "eval", f"{a.name}_{a.split}.json"), "w"), indent=1)
    os.makedirs(os.path.join(ROOT, "outputs", "arxiv_v1_reconstruction", "valid_preds"), exist_ok=True)
    json.dump({"preds": preds}, open(os.path.join(ROOT, "outputs", "arxiv_v1_reconstruction", "valid_preds",
                                                  f"{a.name}_{a.split}.json"), "w"), ensure_ascii=False)
    print(json.dumps({k: out[k] for k in ("step", "cer_dan", "wer_dan", "loer_repaired", "map_cer_repaired",
                                          "loer_raw", "layout_repair_ops", "loer_bounded_pairs") if k in out}))


if __name__ == "__main__":
    main()
