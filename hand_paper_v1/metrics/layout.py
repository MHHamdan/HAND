"""Layout metrics of arXiv v1 Eq. 39-40, LOER and mAP_CER, taken "from DAN" (A-44).

Both are reported twice, as the config leaf `metrics.layout = dan_repaired_and_raw` declares:
  raw on the decoded stream as emitted;
  repaired after DAN's rule-based READ layout repair (hand.basic.post_pocessing_layout.PostProcessingModuleREAD:
             unpaired tokens closed, hierarchy enforced), which DAN's released evaluation applies before scoring.

LOER = graph edit distance(G_gt, G_pred) / (|V_gt| + |E_gt|), micro-averaged, on DAN's READ layout graph
(hand_v2.metrics.layout_metrics.str_to_graph_read, a line-for-line port). mAP_CER = DAN's compute_layout_mAP_per_class /
compute_global_mAP: per class, regions ordered by confidence, a region counts as correct below a CER threshold swept
5 % … 50 %, averaged over thresholds and weighted by the number of reference regions. Confidences are the per-symbol
max softmax probabilities of greedy decoding (greedy_decode(return_scores=True)); without them every region scores 1
and the emitted order is used.
"""
from hand.basic.metric_manager import compute_global_mAP, compute_layout_mAP_per_class
from hand.basic.post_pocessing_layout import PostProcessingModuleREAD
import time

import networkx as nx

from hand_v2.metrics.layout_metrics import READ_MATCHING_TOKENS, loer, loer_items_read, str_to_graph_read

GED_SECONDS = 5.0   # per page graph; exact GED is exponential, past this the best edit path found so far is used

MAX_EXACT_NODES = 60
READ_LAYOUT = set(READ_MATCHING_TOKENS) | set(READ_MATCHING_TOKENS.values())   # exact GED is exponential: above this size (degenerate early-training streams) use the bound


def _ged_timed(g1, g2, budget=GED_SECONDS):
    """DAN-cost GED (hand_v2 graph_edit_distance) under networkx's own `timeout`: returns (value, exact). On timeout
    networkx returns the best edit path found so far (an upper bound); if none was found, the trivial bound is used."""
    t0 = time.monotonic()
    v = nx.graph_edit_distance(
        g1, g2, node_ins_cost=lambda n: 1, node_del_cost=lambda n: 1,
        node_subst_cost=lambda a, b: 0 if a["type"] == b["type"] else 1,
        edge_ins_cost=lambda e: 1, edge_del_cost=lambda e: 1, edge_subst_cost=lambda a, b: 0 if a == b else 1,
        timeout=budget)
    exact = time.monotonic() - t0 < budget
    if v is None:
        v, exact = g1.number_of_nodes() + g1.number_of_edges() + g2.number_of_nodes() + g2.number_of_edges(), False
    return v, exact


def _ged_by_page_timed(g1, g2):
    """Page-wise sum (DAN's rule for multi-page images) of the timed GED. Returns (value, all_exact)."""
    n1 = len([n for n, d in g1.nodes(data=True) if d["type"] == "page"])
    n2 = len([n for n, d in g2.nodes(data=True) if d["type"] == "page"])
    if n1 <= 1 and n2 <= 1:
        return _ged_timed(g1, g2)
    edit, exact = 0, True
    for i in range(1, max(n1, n2) + 1):
        a = g1.subgraph([n for n, d in g1.nodes(data=True) if d["page"] == i]) if i <= n1 else nx.DiGraph()
        b = g2.subgraph([n for n, d in g2.nodes(data=True) if d["page"] == i]) if i <= n2 else nx.DiGraph()
        e, ok = _ged_timed(a, b)
        edit, exact = edit + e, exact and ok
    return edit, exact


def loer_bounded(pairs):
    """DAN LOER, exact while both graphs have <= MAX_EXACT_NODES nodes; otherwise the trivial upper bound
    (delete every predicted node/edge, insert every reference node/edge). Returns (loer, number of bounded pairs)."""
    edits, norm, bounded = 0, 0, 0
    for gt, pred in pairs:
        g_gt = str_to_graph_read(gt)
        n = g_gt.number_of_nodes() + g_gt.number_of_edges()
        try:
            g_pr = str_to_graph_read(pred)
            size_pr = g_pr.number_of_nodes() + g_pr.number_of_edges()
            exact = max(g_gt.number_of_nodes(), g_pr.number_of_nodes()) <= MAX_EXACT_NODES
        except ValueError:                  # malformed raw stream (unpaired tokens): DAN scores repaired streams only
            size_pr, exact = 2 * sum(c in READ_LAYOUT for c in pred), False
        if exact:
            e, ok = _ged_by_page_timed(g_gt, g_pr)
            bounded += 0 if ok else 1
        else:
            e, bounded = n + size_pr, bounded + 1
        edits, norm = edits + e, norm + n
    return (edits / norm if norm else float("nan")), bounded


def repair(pred, score=None):
    """DAN's READ layout repair of one prediction string (and its per-character confidences when given)."""
    pp = PostProcessingModuleREAD()
    out = pp.post_process(pred, score)
    if isinstance(out, tuple):
        return out[0], list(out[1])
    return out, None


def _scores(pred, score):
    if score is None or len(score) != len(pred):
        return [1.0] * len(pred)
    return list(score)


def layout_metrics(preds, gts, scores=None):
    """preds, gts: layout-token streams; scores: per-prediction list of per-symbol confidences (or None).
    Returns {loer_raw, map_cer_raw, loer_repaired, map_cer_repaired, layout_repair_ops}."""
    scores = scores if scores is not None else [None] * len(preds)
    raw_pairs, rep_pairs, raw_ap, rep_ap, n_ops = [], [], [], [], 0
    for p, g, s in zip(preds, gts, scores):
        s = _scores(p, s)
        raw_pairs.append((g, p))
        raw_ap.append(compute_layout_mAP_per_class(g, p, s, READ_MATCHING_TOKENS))
        pp = PostProcessingModuleREAD()
        out = pp.post_process(p, s)
        pr, sr = (out[0], list(out[1])) if isinstance(out, tuple) else (out, None)
        n_ops += int(getattr(pp, "num_op", 0))
        rep_pairs.append((g, pr))
        rep_ap.append(compute_layout_mAP_per_class(g, pr, _scores(pr, sr), READ_MATCHING_TOKENS))
    lr, br = loer_bounded(raw_pairs)
    lp, bp = loer_bounded(rep_pairs)
    return {"loer_raw": lr, "map_cer_raw": float(compute_global_mAP(raw_ap)),
            "loer_repaired": lp, "map_cer_repaired": float(compute_global_mAP(rep_ap)),
            "layout_repair_ops": n_ops, "loer_bounded_pairs": br + bp}
