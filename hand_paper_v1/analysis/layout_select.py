"""Score layout-stream section rules on cached page-system predictions (page_dev selection only).

    python -m hand_paper_v1.analysis.layout_select --cache outputs/arxiv_v1_reconstruction/valid_preds/LAYOUT_single_dev_dev_pages_layout.json
The cache is written by page_factorized --layout-stream (predicted boxes in localiser order, OCR texts, confidences).
Refuses any cache that is not page_dev.
"""
import argparse
import json
import os

from hand_paper_v1.analysis.layout_stream import relayout, serialize, strip_tokens
from hand_paper_v1.analysis.page_factorized import metrics
from hand_paper_v1.localizer.reading_order import load
from hand_paper_v1.metrics.layout import layout_metrics
from hand_paper_v1.training.provenance import ROOT
import functools
import hand_v2.metrics.layout_metrics as _lm

# exact GED is exponential; LOER depends only on the begin-token sequences, so memoise on them (identical values)
_orig = _lm.loer_items_read
_ged = functools.lru_cache(maxsize=None)(_orig)
_lm.loer_items_read = lambda g, p: _ged(_lm.keep_only_tokens(g, "ⓑⓐⓟⓝⓢ"), _lm.keep_only_tokens(p, "ⓑⓐⓟⓝⓢ"))

TS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98)
BASES = ["frozen"] + [f"clf@{t}" for t in TS] + ["anchor", "anchor|clf"] + [f"anchor+clf@{t}" for t in TS]
RULES = BASES + [b + "+pn" for b in BASES]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "experiments", "paragraph_recovery", "eval", "LAYOUT_select_page_dev.json"))
    a = ap.parse_args()
    assert "dev_pages" in os.path.basename(a.cache), "rule selection is done on page_dev only"
    d = json.load(open(a.cache))
    m = load()
    G, cache = d["gts"], d["C_cache"]
    # the 'frozen' rule must reproduce the default stream exactly
    fz = [serialize(*_r(c, "frozen", m))[0] for c in cache]
    assert fz == d["C_layout"], "relayout('frozen') differs from reading_order.order"
    res = {}
    for rule in RULES:
        S = [serialize(*_r(c, rule, m)) for c in cache]
        P = [s for s, _ in S]
        r = layout_metrics(P, G, [sc for _, sc in S])
        r["stream_text_cer"] = metrics([strip_tokens(p) for p in P], G)["cer"]
        r["sections_pred"] = sum(p.count("ⓢ") for p in P)
        res[rule] = r
        print(f"{rule:22s} LOER {100 * r['loer_raw']:6.2f} / rep {100 * r['loer_repaired']:6.2f}  mAP {100 * r['map_cer_raw']:6.2f}"
              f" / rep {100 * r['map_cer_repaired']:6.2f}  sections {r['sections_pred']}  stream CER {100 * r['stream_text_cer']:.3f}", flush=True)
    best = min(RULES, key=lambda k: (round(res[k]["loer_raw"], 12), -res[k]["map_cer_raw"], RULES.index(k)))
    out = {"split": "page_dev", "pages": len(G), "sections_ref": sum(g.count("ⓢ") for g in G), "rules": res,
           "selected": best, "criterion": "lowest page_dev LOER (raw); ties: higher mAP-CER, then list order"}
    json.dump(out, open(a.out, "w"), indent=1)
    print("selected", best)


def _r(c, rule, m):
    t, s, l, b = relayout(c["boxes"], c["texts"], c["scores"], c["W"], c["H"], rule, m)
    return t, l, b, s


if __name__ == "__main__":
    main()
