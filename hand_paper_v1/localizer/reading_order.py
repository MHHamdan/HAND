"""Learned page reading order for the factorised system.

READ page references are ordered: page number, then section by section, each section's marginal annotations
followed by its body lines (a section = one body paragraph). From predicted line boxes only:
  1. region classifier: box geometry -> body / annotation / page_number
  2. section-start classifier: for each body line (top-to-bottom), whether it begins a new body paragraph
     (gap and pitch to the previous body line, indentation, own / previous width, annotation at the same level)
  3. order: page numbers; then for every section, the annotation lines assigned to it (annotation top inside the
     section's vertical span, else nearest section), then its body lines.
Both classifiers are gradient-boosted trees fitted on TRAIN pages (page_train) with GT boxes and region labels;
selection on page_dev only.

    python -m hand_paper_v1.localizer.reading_order --fit      # writes outputs/localizer/reading_order.pkl
"""
import argparse
import os
import pickle

import numpy as np

from hand_paper_v1.training.provenance import ROOT

MODEL = os.path.join(ROOT, "outputs", "localizer", "reading_order.pkl")
MODES = ("body", "annotation", "page_number")
y = lambda l: (l["top"] + l["bottom"]) / 2


def region_features(lines, W, H):
    if not lines:
        return np.zeros((0, 8))
    hs = np.array([l["bottom"] - l["top"] for l in lines], float)
    ws = np.array([l["right"] - l["left"] for l in lines], float)
    medw, medh = np.median(ws), np.median(hs)
    f = []
    for l, h, w in zip(lines, hs, ws):
        cx = (l["left"] + l["right"]) / 2
        n_same = sum(1 for o in lines if o is not l and abs(y(o) - y(l)) < 0.5 * medh)
        f.append([cx / W, y(l) / H, w / W, h / medh, w / medw, l["left"] / W, l["right"] / W, n_same])
    return np.array(f)


def start_features(body, annots):
    if len(body) < 2:
        return np.zeros((0, 6))
    medh = np.median([b["bottom"] - b["top"] for b in body])
    minleft = min(b["left"] for b in body)
    maxw = max(b["right"] - b["left"] for b in body)
    f = []
    for i in range(1, len(body)):
        b, p = body[i], body[i - 1]
        f.append([(b["top"] - p["bottom"]) / medh, (y(b) - y(p)) / medh, (b["left"] - minleft) / medh,
                  (b["right"] - b["left"]) / maxw, (p["right"] - p["left"]) / maxw,
                  float(any(abs(a["top"] - b["top"]) < medh for a in annots))])
    return np.array(f)


def order(lines, W, H, model=None):
    """lines: dicts with top/bottom/left/right (and optionally "mode" from GT for oracle use). Returns (ordered, modes)."""
    model = model or load()
    if not lines:
        return [], []
    modes = [MODES[k] for k in model["region"].predict(region_features(lines, W, H))]
    pn = sorted([l for l, m in zip(lines, modes) if m == "page_number"], key=y)
    an = sorted([l for l, m in zip(lines, modes) if m == "annotation"], key=y)
    bd = sorted([l for l, m in zip(lines, modes) if m == "body"], key=y)
    starts = set()
    if len(bd) >= 2:
        pr = model["start"].predict(start_features(bd, an))
        starts = {i + 1 for i, s in enumerate(pr) if s}
    secs = []
    for i, b in enumerate(bd):
        if i == 0 or i in starts:
            secs.append([])
        secs[-1].append(b)
    assign = {k: [] for k in range(len(secs))}
    for a_ in an:
        if not secs:
            break
        k = min(range(len(secs)), key=lambda k: 0 if secs[k][0]["top"] - 40 <= a_["top"] <= secs[k][-1]["bottom"]
                else 1 + min(abs(a_["top"] - secs[k][0]["top"]), abs(a_["top"] - secs[k][-1]["bottom"])))
        assign[k].append(a_)
    out, blocks = list(pn), list(range(len(pn)))          # every page-number line its own block
    layout = [("page_number", -1)] * len(pn)              # (region, section id) per output line
    b_id = len(pn)
    for k, s in enumerate(secs):
        if assign[k]:
            out += assign[k]; blocks += [b_id] * len(assign[k]); b_id += 1
            layout += [("annotation", k)] * len(assign[k])
        out += s; blocks += [b_id] * len(s); b_id += 1
        layout += [("body", k)] * len(s)
    if not secs:
        out += an; blocks += [b_id] * len(an)
        layout += [("annotation", 0)] * len(an)
    order.last_blocks = blocks                         # block id per output line (newline only within a block)
    order.last_layout = layout
    return out, modes


def load():
    return pickle.load(open(MODEL, "rb"))


def fit():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from hand_paper_v1.localizer.pages import page_items
    import pickle as pk
    from hand_paper_v1.datasets.read2016 import FORMATTED, SETS
    from PIL import Image
    gt = pk.load(open(os.path.join(FORMATTED, SETS["single_page"], "labels.pkl"), "rb"))["ground_truth"]["train"]
    RX, RY, SX, SY = [], [], [], []
    for it in page_items("page_train"):
        W, H = Image.open(it["image"]).size
        ls = it["lines"]
        RX.append(region_features(ls, W, H)); RY += [MODES.index(l["mode"]) for l in ls]
        bd = sorted([l for l in ls if l["mode"] == "body"], key=y)
        an = [l for l in ls if l["mode"] == "annotation"]
        pg = gt[it["name"]]["pages"][0]
        firsts = {(p["lines"][0]["top"], p["lines"][0]["left"]) for p in pg["paragraphs"] if p["mode"] == "body"}
        if len(bd) >= 2:
            SX.append(start_features(bd, an)); SY += [int((b["top"], b["left"]) in firsts) for b in bd[1:]]
    reg = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(np.concatenate(RX), RY)
    st = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(np.concatenate(SX), SY)
    os.makedirs(os.path.dirname(MODEL), exist_ok=True)
    pickle.dump({"region": reg, "start": st}, open(MODEL, "wb"))
    return {"region": reg, "start": st}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", action="store_true")
    a = ap.parse_args()
    if a.fit:
        fit()
    # dev check with GT boxes: region accuracy, start F1, ordering CER (GT text)
    from PIL import Image
    from hand_paper_v1.localizer.pages import page_items
    from hand_paper_v1.analysis.page_factorized import neutral
    from hand_paper_v1.metrics.text import text_metrics
    m = load()
    items = page_items("page_dev")
    acc, n, P, G = 0, 0, [], []
    for it in items:
        W, H = Image.open(it["image"]).size
        lines = [dict(l) for l in it["lines"]]
        o, modes = order(lines, W, H, m)
        acc += sum(md == l["mode"] for md, l in zip(modes, lines)); n += len(lines)
        P.append("\n".join(l["text"] for l in o)); G.append(it["text"])
    print({"region_accuracy": acc / n, "ordering_cer_gt_text": text_metrics(P, [neutral(g) for g in G])["cer_dan"]})


if __name__ == "__main__":
    main()
