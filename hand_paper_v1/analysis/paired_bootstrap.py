"""Paired page-cluster bootstrap of the validation CER difference between two line checkpoints.

Lines from one scan are not independent, so whole validation scans are resampled with replacement (the
per-page paired bootstrap of the FasterHAND ablations, at line granularity). CER is the DAN definition,
pooled over the resampled lines. Reads the per-line predictions written by analysis.line_diagnostic (outputs/arxiv_v1_reconstruction/valid_preds,
git-ignored); writes only summary statistics to the tracked diagnostics directory.
Validation only; never touches the test split.

    python -m hand_paper_v1.analysis.paired_bootstrap --a r2A_E2_s0 --b r2B_aug2_s0
"""
import argparse
import json
import os

import editdistance
import numpy as np

from hand.basic.metric_manager import format_string_for_cer
from hand_paper_v1.analysis.line_diagnostic import PREDS
from hand_paper_v1.metrics.text import strip_layout
from hand_paper_v1.training.provenance import ROOT

DIAG = os.path.join(ROOT, "experiments", "arxiv_v1_reconstruction", "diagnostics")


def per_line(preds, gts):
    e, n = [], []
    for p, g in zip(preds, gts):
        pc, gc = format_string_for_cer(strip_layout(p), None), format_string_for_cer(strip_layout(g), None)
        e.append(editdistance.eval(pc, gc))
        n.append(len(gc))
    return np.array(e, dtype=np.int64), np.array(n, dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="reference diagnostic name")
    ap.add_argument("--b", required=True, help="candidate diagnostic name")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    A, B = (json.load(open(os.path.join(PREDS, f"{n}.json"))) for n in (a.a, a.b))
    assert A["names"] == B["names"] and A["gts"] == B["gts"], "the two runs were not decoded on the same lines"
    ea, n = per_line(A["preds"], A["gts"])
    eb, _ = per_line(B["preds"], B["gts"])
    scans = sorted(set(A["scans"]))
    idx = np.array([scans.index(s) for s in A["scans"]])
    pa, pb, pn = (np.bincount(idx, w, len(scans)) for w in (ea, eb, n))      # per-scan sums
    rng = np.random.default_rng(a.seed)
    draw = rng.integers(0, len(scans), (a.n_boot, len(scans)))
    d = (pb[draw].sum(1) - pa[draw].sum(1)) / pn[draw].sum(1)
    delta = (eb.sum() - ea.sum()) / n.sum()
    out = {"a": a.a, "b": a.b, "a_sha256": A["checkpoint_sha256"], "b_sha256": B["checkpoint_sha256"],
           "lines": int(len(n)), "scans": len(scans), "n_boot": a.n_boot, "seed": a.seed,
           "cer_a": float(ea.sum() / n.sum()), "cer_b": float(eb.sum() / n.sum()),
           "delta_b_minus_a": float(delta), "boot_sd": float(d.std(ddof=1)),
           "ci95": np.percentile(d, [2.5, 97.5]).tolist(),
           "p_two_sided": float(min(1.0, 2 * min((d >= 0).mean(), (d <= 0).mean()))),
           "lines_b_better": int((eb < ea).sum()), "lines_a_better": int((ea < eb).sum()),
           "scans_b_better": int((pb < pa).sum()), "scans_a_better": int((pa < pb).sum())}
    json.dump(out, open(os.path.join(DIAG, f"paired_{a.a}__{a.b}.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
