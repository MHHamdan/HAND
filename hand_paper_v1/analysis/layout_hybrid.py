"""D-047 hybrid layout stream (declared 2026-11-22; page_dev selection, validation once; every test split closed).

Structure from the end-to-end page model R3E (its own decoded layout-token stream: region types, section membership and
region order); text, boxes and confidences from the FINAL factorised system (D-046 localiser, six-model line ensemble,
cache written by page_factorized --layout-stream).

  1. parse_stream: R3E stream -> ordered regions {type: page_number | annotation | body, section, lines}.
     Tolerant of malformed streams: an unclosed region is closed by the next region / section / page token; text outside
     any region opens an implicit body region; a region outside ⓢ…Ⓢ gets a section of its own (page numbers: -1).
  2. assign: every factorised line is matched to at most one decoded line (one-to-one greedy on normalised edit distance
     ned = ed / max(len a, len b), accepted while ned <= thr). Ties: smaller |vertical rank of the factorised line -
     stream rank of the decoded line| (both normalised to [0, 1]), then factorised order, then stream order.
     A matched line takes the region of its decoded line; an unmatched line takes the region of the nearest matched line
     in the factorised reading order (localizer/reading_order.order; equal distance -> the preceding one).
     Pages where nothing matches keep the factorised D-043 anchor stream (counted as fallbacks).
  3. regions without any line are dropped; within a region lines keep the factorised reading order; regions keep the
     R3E order; serialised with layout_stream.serialize (reference grammar, ensemble confidences).

The text inside the stream is the factorised text; only its line order and region boundaries differ from the deployed
text prediction, whose CER is unchanged (stream-text CER is reported separately, as a diagnostic).

    python -m hand_paper_v1.analysis.layout_hybrid --split dev_pages --select
    python -m hand_paper_v1.analysis.layout_hybrid --split valid --thr <selected>
"""
import argparse
import functools
import json
import os

import editdistance

from hand_paper_v1.analysis.layout_stream import ANN, BODY, NUM, PAGE, SEC, relayout, serialize, strip_tokens

TYPE_OF = {NUM[0]: "page_number", ANN[0]: "annotation", BODY[0]: "body"}
END_TOKS = {NUM[1], ANN[1], BODY[1]}
THRS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0)


def parse_stream(s):
    """Layout-token stream -> list of {"type", "section", "lines"} in stream order (empty lines removed)."""
    regions, cur, sec, open_sec, n_sec = [], None, -1, False, 0

    def close():
        nonlocal cur
        if cur is not None:
            cur["lines"] = [l for l in "".join(cur.pop("buf")).split("\n") if l.strip()]
            regions.append(cur)
            cur = None

    def new_region(typ):
        nonlocal cur, n_sec
        if typ == "page_number":
            s_id = -1
        elif open_sec:
            s_id = sec
        else:                                           # region outside any section: a section of its own
            s_id, n_sec = n_sec, n_sec + 1
        cur = {"type": typ, "section": s_id, "buf": []}

    for ch in s:
        if ch in TYPE_OF:
            close(); new_region(TYPE_OF[ch])
        elif ch in END_TOKS:
            close()
        elif ch == SEC[0]:
            close(); sec, n_sec, open_sec = n_sec, n_sec + 1, True
        elif ch == SEC[1]:
            close(); open_sec = False
        elif ch in PAGE:
            close()
        else:
            if cur is None:
                if ch == "\n" or ch.isspace():
                    continue
                new_region("body")
            cur["buf"].append(ch)
    close()
    return [r for r in regions if r["lines"]]


def ned(a, b):
    return editdistance.eval(a, b) / max(len(a), len(b), 1)


def assign(f_texts, f_y, regions, thr):
    """f_texts: factorised line texts in factorised reading order; f_y: their vertical centres.
    Returns (region index per factorised line or None when nothing matched on the page, number of matched lines)."""
    dec = [(k, t) for k, r in enumerate(regions) for t in r["lines"]]
    n, m = len(f_texts), len(dec)
    if not n:
        return [], 0
    if not m:
        return None, 0
    vr = sorted(range(n), key=lambda i: (f_y[i], i))
    vrank = [0.0] * n
    for r_, i in enumerate(vr):
        vrank[i] = r_ / max(1, n - 1)
    pairs = []
    for i, t in enumerate(f_texts):
        for j, (_, d) in enumerate(dec):
            c = ned(t, d)
            if c <= thr:
                pairs.append((c, abs(vrank[i] - j / max(1, m - 1)), i, j))
    pairs.sort()
    reg, used_f, used_d = [None] * n, set(), set()
    for c, _, i, j in pairs:
        if i in used_f or j in used_d:
            continue
        used_f.add(i); used_d.add(j); reg[i] = dec[j][0]
    matched = [i for i in range(n) if reg[i] is not None]
    if not matched:
        return None, 0
    out = list(reg)
    for i in range(n):
        if out[i] is None:
            out[i] = reg[min(matched, key=lambda q: (abs(q - i), q > i))]
    return out, len(matched)


def hybrid_page(r3e_stream, cache, thr, model=None):
    """One page: R3E stream + factorised cache entry (boxes / texts / scores in localiser order, W, H).
    Returns (stream, confidences, info)."""
    from hand_paper_v1.localizer.reading_order import order, y
    boxes = [dict(b) for b in cache["boxes"]]
    texts, scores = cache["texts"], cache["scores"] or [None] * len(cache["texts"])
    info = {"fallback": False, "lines": len(boxes), "matched": 0}
    regions = parse_stream(r3e_stream)
    if boxes:
        ordered, _ = order(boxes, cache["W"], cache["H"], model)
        pos = {id(b): k for k, b in enumerate(boxes)}
        idx = [pos[id(b)] for b in ordered]
    else:
        idx = []
    reg, info["matched"] = assign([texts[i] for i in idx], [y(boxes[i]) for i in idx], regions, thr)
    if reg is None:                                     # nothing matched: factorised D-043 anchor stream
        info["fallback"] = True
        t, s, l, b = relayout(cache["boxes"], texts, cache["scores"], cache["W"], cache["H"], "anchor", model)
        st, sc = serialize(t, l, b, s)
        return st, sc, info
    T, L, B, S = [], [], [], []
    for k, r in enumerate(regions):                     # R3E region order; factorised order inside a region
        members = [i for i, rk in zip(idx, reg) if rk == k]
        for i in members:
            T.append(texts[i]); S.append(scores[i]); L.append((r["type"], r["section"])); B.append(k)
    info["regions_r3e"], info["regions_kept"] = len(regions), len(set(B))
    st, sc = serialize(T, L, B, S)
    return st, sc, info


# ------------------------------------------------------------------------------------------------------------------
R = os.path.join("outputs", "arxiv_v1_reconstruction", "valid_preds")
INPUTS = {"dev_pages": (f"{R}/D047_fact_anchor_dev_dev_pages_layout.json", f"{R}/r3E_final_dev_document.json", "dev_document"),
          "valid": (f"{R}/D047_fact_anchor_valid_valid_layout.json", f"{R}/r3E_final_valid.json", "valid")}
R3E_CKPT = os.path.join("outputs", "arxiv_v1_reconstruction", "r3E_strict_page_s0", "single_page_best.pt")


def _fast_loer():
    """exact GED is exponential; LOER depends only on the begin-token sequences -> memoise (identical values)."""
    import hand_v2.metrics.layout_metrics as lm
    if not getattr(lm, "_d047_memo", False):
        orig = lm.loer_items_read
        ged = functools.lru_cache(maxsize=None)(orig)
        lm.loer_items_read = lambda g, p: ged(lm.keep_only_tokens(g, "ⓑⓐⓟⓝⓢ"), lm.keep_only_tokens(p, "ⓑⓐⓟⓝⓢ"))
        lm._d047_memo = True
        import hand_paper_v1.metrics.layout as ml
        ml.loer_items_read = lm.loer_items_read
    return lm


def score(P, G, S):
    from hand_paper_v1.analysis.page_factorized import metrics
    from hand_paper_v1.metrics.layout import layout_metrics
    r = layout_metrics(P, G, S)
    r["stream_text_cer"] = metrics([strip_tokens(p) for p in P], G)["cer"]
    r["sections_pred"] = sum(p.count(SEC[0]) for p in P)
    return r


def per_page_loer(P, G):
    lm = _fast_loer()
    out = []
    for p, g in zip(P, G):
        e, n = lm.loer_items_read(g, p)
        out.append((e, n))
    return out


def _check_order(G, split):
    """the R3E predictions follow READ2016Level('single_page', split) order; it must equal the factorised order."""
    import torch
    from hand_paper_v1.datasets.read2016 import READ2016Level, load_charset, set_canvas
    from hand_paper_v1.training.provenance import ROOT
    cfg = torch.load(os.path.join(ROOT, R3E_CKPT), map_location="cpu", weights_only=False)["config"]
    set_canvas(cfg)
    ds = READ2016Level("single_page", split, cfg, load_charset())
    assert [it["text"] for it in ds.items] == G, "R3E and factorised page order differ"
    return [it["name"] for it in ds.items]


def main():
    from hand_paper_v1.localizer.reading_order import load
    from hand_paper_v1.training.provenance import ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["dev_pages", "valid"])
    ap.add_argument("--select", action="store_true", help="tune the match threshold (page_dev only)")
    ap.add_argument("--thr", type=float, default=None)
    a = ap.parse_args()
    assert not os.environ.get("HAND_FINAL_TEST"), "D-047 never reads a test split"
    assert not a.select or a.split == "dev_pages", "the threshold is selected on page_dev only"
    assert a.select or a.thr is not None
    cache_p, r3e_p, ds_split = INPUTS[a.split]
    d = json.load(open(os.path.join(ROOT, cache_p)))
    E = json.load(open(os.path.join(ROOT, r3e_p)))["preds"]
    G, cache = d["gts"], d["C_cache"]
    assert len(E) == len(G) == len(cache)
    names = _check_order(G, ds_split)
    _fast_loer()
    m = load()
    res = {"split": a.split, "pages": len(G), "sections_ref": sum(g.count(SEC[0]) for g in G),
           "inputs": {"factorised_cache": cache_p, "r3e_preds": r3e_p}}
    res["a_r3e"] = score(E, G, None)                     # confidences 1.0 (strings only); LOER is confidence-free
    res["a_r3e"]["note"] = "mAP-CER here with confidence 1.0; with R3E's own confidences see eval/r3E_final_<split>.json"
    res["b_factorised_anchor"] = score(d["C_layout"], G, d["C_scores"])
    assert d["rule"] == "anchor"
    thrs = THRS if a.select else (a.thr,)
    hyb = {}
    for t in thrs:
        out = [hybrid_page(e, c, t, m) for e, c in zip(E, cache)]
        P, S, I = [o[0] for o in out], [o[1] for o in out], [o[2] for o in out]
        r = score(P, G, S)
        r["fallback_pages"] = sum(i["fallback"] for i in I)
        r["matched_lines"] = sum(i["matched"] for i in I)
        r["lines"] = sum(i["lines"] for i in I)
        hyb[t] = (r, P, S)
        print(f"thr {t:4.2f}  LOER {100 * r['loer_raw']:6.2f} / rep {100 * r['loer_repaired']:6.2f}  mAP {100 * r['map_cer_raw']:6.2f}"
              f" / rep {100 * r['map_cer_repaired']:6.2f}  sections {r['sections_pred']}  stream CER {100 * r['stream_text_cer']:.3f}"
              f"  matched {r['matched_lines']}/{r['lines']}  fallback {r['fallback_pages']}", flush=True)
    res["c_hybrid"] = {str(t): v[0] for t, v in hyb.items()}
    best = min(thrs, key=lambda t: (round(hyb[t][0]["loer_raw"], 12), -hyb[t][0]["map_cer_raw"],
                                    hyb[t][0]["stream_text_cer"], t))
    res["selected_thr"] = best
    res["criterion"] = "lowest page_dev LOER (raw); ties: higher mAP-CER (raw), lower stream-text CER, smaller threshold"
    P = hyb[best][1]
    pa, pb, pc = per_page_loer(E, G), per_page_loer(d["C_layout"], G), per_page_loer(P, G)
    res["per_page"] = [{"page": n, "ref_nodes_edges": a_[1], "loer_edits_r3e": a_[0], "loer_edits_fact_anchor": b_[0],
                        "loer_edits_hybrid": c_[0], "sections_ref": g.count(SEC[0]), "sections_r3e": e.count(SEC[0]),
                        "sections_hybrid": p.count(SEC[0]), "ann_ref": g.count(ANN[0]), "ann_hybrid": p.count(ANN[0]),
                        "pn_ref": g.count(NUM[0]), "pn_hybrid": p.count(NUM[0])}
                       for n, a_, b_, c_, g, e, p in zip(names, pa, pb, pc, G, E, P)]
    tag = "select_page_dev" if a.select else f"{a.split}_thr{best}"
    os.makedirs(os.path.join(ROOT, "experiments", "paragraph_recovery", "eval"), exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, "experiments", "paragraph_recovery", "eval", f"D047_hybrid_{tag}.json"), "w"), indent=1)
    json.dump({"gts": G, "hybrid": P, "scores": hyb[best][2], "thr": best},
              open(os.path.join(ROOT, R, f"D047_hybrid_{tag}.json"), "w"), ensure_ascii=False)
    print("selected" if a.select else "thr", best)


if __name__ == "__main__":
    main()
