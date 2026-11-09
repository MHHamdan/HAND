"""Full-page line labels for localiser training.

page_train = official TRAIN single pages except the 35 pages of the dev_document scans (Seite0320-0354);
page_dev = those 35 pages (clean for localiser selection; contaminated for OCR recognition);
page_valid = official validation pages (evaluation only). Each line carries its region type ("mode").
"""
import json
import os
import pickle

from hand_paper_v1.datasets.read2016 import FORMATTED, SETS
from hand_paper_v1.datasets.read2016 import INTERNAL_SPLIT_DIR
from hand_paper_v1.training.provenance import ROOT

MODES = ("body", "annotation", "page_number")


def _held_texts():
    from hand_paper_v1.config import load_config
    from hand_paper_v1.datasets.read2016 import READ2016Level, load_charset
    p2s = json.load(open(os.path.join(INTERNAL_SPLIT_DIR, "paragraph_internal_dev_document_holdout.json")))
    held = set(p2s["held_out_scans"])
    cfg, _ = load_config()
    lines = READ2016Level("line", "train", cfg, load_charset())
    return {it["text"] for it in lines.items if os.path.basename(it["scan_path"]) in held}


def page_items(split):
    gt = pickle.load(open(os.path.join(FORMATTED, SETS["single_page"], "labels.pkl"), "rb"))["ground_truth"]
    base = "valid" if split == "page_valid" else "train"
    names = sorted(gt[base], key=lambda n: int(n.split("_")[1].split(".")[0]))
    if base == "train":
        held = _held_texts()
        def is_dev(n):
            ls = [l["text"] for p in gt[base][n]["pages"][0]["paragraphs"] for l in p["lines"]]
            return bool(ls) and sum(t in held for t in ls) / len(ls) > 0.8
        names = [n for n in names if is_dev(n) == (split == "page_dev")]
    return [{"name": n, "image": os.path.join(FORMATTED, SETS["single_page"], base, n), "text": gt[base][n]["text"],
             "lines": [dict(l, mode=p["mode"]) for p in gt[base][n]["pages"][0]["paragraphs"] for l in p["lines"]]}
            for n in names]
