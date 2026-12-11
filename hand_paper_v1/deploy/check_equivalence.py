"""Release equivalence: the deployed pipeline must reproduce the frozen evaluation outputs exactly (VALIDATION only).

For each configuration, the first N validation samples are read through `hand_paper_v1.deploy` from the exported model
bundle and compared, string for string, with the predictions the frozen evaluators saved for the same samples.
Needs the formatted datasets and the saved validation predictions (outputs/arxiv_v1_reconstruction/valid_preds/);
test splits are never read.

    HAND_BUNDLE=outputs/hand_demo_bundle python -m hand_paper_v1.deploy.check_equivalence --n 5
"""
import argparse
import json
import os

import numpy as np
from PIL import Image

from hand_paper_v1.deploy.pipeline import get_system
from hand_paper_v1.training.provenance import ROOT

PREDS = os.path.join(ROOT, "outputs", "arxiv_v1_reconstruction", "valid_preds")
# (corpus, level, decoding, saved predictions, key of the deployable mode)
CASES = [("READ", "paragraph", "rescored", "fpp_READ_paragraph_valid.json", "C_full_system"),
         ("READ", "single_page", "rescored", "fpp_READ_single_valid.json", "C"),
         ("READ", "double_page", "rescored", "fpp_READ_double_valid.json", "D2B"),
         ("READ", "triple_page", "rescored", "fpp_READ_triple_valid.json", "T3B"),
         ("RIMES", "paragraph", "rescored", "fpp_RIMES_paragraph_valid.json", "C_full_system"),
         ("IAM", "paragraph", "rescored", "fpp_IAM_paragraph_valid.json", "C_full_system"),
         ("IAM", "paragraph", "greedy", "fz_iam_d058_valid.json", "C_full_system"),
         ("KHATT", "paragraph", "greedy", "fz_khatt_d060_valid.json", "C_full_system")]
DATASET = {"READ": "READ_2016", "RIMES": "RIMES_2011", "IAM": "IAM_RWTH", "KHATT": "KHATT"}


def images(corpus, level):
    from hand_paper_v1.datasets import read2016
    if level == "paragraph":
        if corpus == "READ":
            from hand_paper_v1.config import load_config
            cfg, _ = load_config()
            return [it["image"] for it in read2016.READ2016Level("paragraph", "valid", cfg, read2016.load_charset(cfg)).items]
        from hand_paper_v1.datasets.corpora import build_items
        return [it["image"] for it in build_items(DATASET[corpus], "paragraph", "valid")]
    if level == "single_page":
        import pickle
        d = os.path.join(read2016.FORMATTED, read2016.SETS["single_page"])
        names = sorted(pickle.load(open(os.path.join(d, "labels.pkl"), "rb"))["ground_truth"]["valid"],
                       key=lambda n: int(n.split("_")[1].split(".")[0]))
        return [os.path.join(d, "valid", n) for n in names]
    from hand_paper_v1.analysis.double_page import double_items, triple_items
    return [it["image"] for it in (double_items("double_valid") if level == "double_page" else triple_items("triple_valid"))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--only", default=None, help="comma list of corpus:level:decoding")
    a = ap.parse_args()
    report, ok = [], True
    for corpus, level, decoding, fn, key in CASES:
        if a.only and f"{corpus}:{level}:{decoding}" not in a.only.split(","):
            continue
        saved = json.load(open(os.path.join(PREDS, fn)))[key]
        ims = images(corpus, level)
        assert len(ims) == len(saved), (fn, len(ims), len(saved))
        system = get_system(corpus)
        match = 0
        for path, want in list(zip(ims, saved))[:a.n]:
            r = system.recognize(np.asarray(Image.open(path).convert("RGB")), level, decoding)
            match += r.evaluated_text == want
            if r.evaluated_text != want:
                print("MISMATCH", corpus, level, decoding, os.path.basename(path))
        report.append({"corpus": corpus, "level": level, "decoding": decoding, "samples": min(a.n, len(saved)), "identical": match})
        ok &= match == min(a.n, len(saved))
        print(report[-1], flush=True)
    print("EQUIVALENCE", "PASS" if ok else "FAIL")
    return report, ok


if __name__ == "__main__":
    main()
