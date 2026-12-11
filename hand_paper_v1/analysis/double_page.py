"""Double-page zero-tuning transfer of the fixed single-page system.

Data (formatted/READ_2016_double_page_sem_dan, DAN construction, read2016_formatter.format_read2016_double_page):
two scans with the same written page number, concatenated side by side (np.concatenate axis=1, no gutter added,
unequal widths); reference = "ⓟ" + left page label + "Ⓟ" + "ⓟ" + right page label + "Ⓟ" (left = earlier scan).
The fixed system (experiments/paragraph_recovery/frozen/PAGE_RECOVERY_V2.json: localiser M1 x 3 @ 0.8, learned order
with block separators, recognizer x 4, crop-dependent line cap) is applied unchanged:

  O1    GT page split + GT line boxes in reference order + fixed OCR           -> recognition floor
  O2    GT page split + fixed page system per page                              -> layout transfer without split error
  D2-A  whole spread through the fixed page system                              -> direct transfer
  D2-B  reference-free gutter split + fixed page system per page, texts concatenated left then right

Gutter split (deployable, no GT): x = argmin of the column-mean intensity over the central 30 % of the spread (the
binding shadow where the two scans meet). Page texts are joined with no separator: the reference's page tokens are
removed by the DAN metric, exactly like the single-page rule between blocks.

    python -m hand_paper_v1.analysis.double_page --split double_dev --name d2_zero
"""
import argparse
import json
import os
import pickle

import editdistance
import numpy as np
import torch
from PIL import Image

from hand.basic.metric_manager import format_string_for_cer
from hand_paper_v1.analysis.factorized_pipeline import crop
from hand_paper_v1.analysis.freerun_diagnosis import align_lines
from hand_paper_v1.analysis.layout_stream import oracle_stream, relayout, serialize, strip_tokens
from hand_paper_v1.analysis.line_ensemble import ensemble_decode, set_line_cap
from hand_paper_v1.analysis.page_factorized import FROZEN_REC, metrics, neutral, ref_lines, sdi
from hand_paper_v1.datasets.read2016 import FORMATTED, load_charset, pad_images, set_canvas
from hand_paper_v1.localizer.model import GEOM, LineCoreNet, decode, set_geometry
from hand_paper_v1.localizer.reading_order import order as ro
from hand_paper_v1.localizer.train import match
from hand_paper_v1.models.hand import HANDModel
from hand_paper_v1.datasets.read2016 import INTERNAL_SPLIT_DIR
from hand_paper_v1.training.provenance import ROOT

DOUBLE = os.path.join(FORMATTED, "READ_2016_double_page_sem_dan")
SINGLE = os.path.join(FORMATTED, "READ_2016_page_sem_dan")
V2 = json.load(open(os.path.join(ROOT, "experiments", "paragraph_recovery", "frozen", "PAGE_RECOVERY_V2.json")))
V2_LOC = [m["path"] for m in V2["localizer"]["members"]]
if os.environ.get("HAND_LOCALIZERS"):             # localiser ensemble override (comma list); PAGE_RECOVERY_V2 otherwise
    V2_LOC = [p.strip() for p in os.environ["HAND_LOCALIZERS"].split(",") if p.strip()]
V2_THR = V2["localizer"]["threshold"]
if os.environ.get("HAND_LOC_THR"):               # localiser threshold override; 0.8 otherwise
    V2_THR = float(os.environ["HAND_LOC_THR"])
GUTTER_BAND = 0.35
TRIPLE = os.path.join(FORMATTED, "READ_2016_triple_page_sem_dan")   # hand_v2/data/format_read_dan_splits.py --levels triple_page
TRIPLE_WIDTH = (1044, 1321)   # page-width constraint: TRAIN triple pages (page_train scans) 1,084-1,281 px +- 40


def gutter_split3(rgb):
    """Two gutters of a triple spread (reference-free): the pair (b1, b2) minimising the summed column-mean intensity
    with all three page widths inside TRIPLE_WIDTH."""
    col = rgb.mean(axis=(0, 2))
    W = rgb.shape[1]
    lo_w, hi_w = TRIPLE_WIDTH
    best = None
    for b1 in range(lo_w, hi_w + 1):
        lo, hi = max(b1 + lo_w, W - hi_w), min(b1 + hi_w, W - lo_w)
        if hi < lo:
            continue
        j = lo + int(np.argmin(col[lo:hi + 1]))
        if best is None or col[b1] + col[j] < best[0]:
            best = (col[b1] + col[j], b1, j)
    return [best[1], best[2]]


def triple_items(split):
    """triple_dev = TRAIN triples whose 3 source scans are all dev_document scans (Seite0320-0354, = page_dev);
    triple_valid = official validation triples."""
    g = pickle.load(open(os.path.join(TRIPLE, "labels.pkl"), "rb"))["ground_truth"]
    prov = json.load(open(os.path.join(TRIPLE, "provenance.json")))
    base = {"triple_valid": "valid", "triple_test": "test"}.get(split, "train")
    held = set(json.load(open(os.path.join(INTERNAL_SPLIT_DIR, "paragraph_internal_dev_document_holdout.json")))["held_out_scans"])
    out = []
    for n in sorted(g[base], key=lambda n: int(n.split("_")[1].split(".")[0])):
        sc = prov[base][n]
        if base == "train" and not all(x in held for x in sc) == (split == "triple_dev"):
            continue
        if base == "train" and split == "triple_train" and any(x in held for x in sc):
            continue
        v = g[base][n]
        pages = [{"text": "ⓟ" + p["text"] + "Ⓟ", "width": p["page_width"],
                  "lines": [dict(l, mode=pa["mode"]) for pa in p["paragraphs"] for l in pa["lines"]]} for p in v["pages"]]
        out.append({"name": n, "image": os.path.join(TRIPLE, base, n), "text": v["text"], "pages": pages, "source_pages": sc})
    return out


def gutter_split(rgb):
    col = rgb.mean(axis=(0, 2))
    W = rgb.shape[1]
    lo, hi = int(GUTTER_BAND * W), int((1 - GUTTER_BAND) * W)
    return lo + int(np.argmin(col[lo:hi]))


def double_items(split):
    """double_dev = TRAIN spreads whose two pages are both page_dev scans (localiser-clean; OCR memorised);
    double_train = TRAIN spreads of page_train pages; double_valid = official validation spreads."""
    g = pickle.load(open(os.path.join(DOUBLE, "labels.pkl"), "rb"))["ground_truth"]
    s = pickle.load(open(os.path.join(SINGLE, "labels.pkl"), "rb"))["ground_truth"]
    base = {"double_valid": "valid", "double_test": "test"}.get(split, "train")
    keep = None
    if base == "train":
        from hand_paper_v1.localizer.pages import page_items
        keep = {it["name"] for it in page_items("page_dev" if split == "double_dev" else "page_train")}
    stext = {v["text"]: k for k, v in s[base].items()}
    out = []
    for n in sorted(g[base], key=lambda n: int(n.split("_")[1].split(".")[0])):
        v = g[base][n]
        src = [stext["ⓟ" + p["text"] + "Ⓟ"] for p in v["pages"]]
        if keep is not None and not all(x in keep for x in src):
            continue
        pages = []
        for p in v["pages"]:
            pages.append({"text": "ⓟ" + p["text"] + "Ⓟ", "width": p["page_width"],
                          "lines": [dict(l, mode=pa["mode"]) for pa in p["paragraphs"] for l in pa["lines"]]})
        out.append({"name": n, "image": os.path.join(DOUBLE, base, n), "text": v["text"], "pages": pages,
                    "source_pages": src})
    return out


def shift(b, dx):
    return dict(b, left=b["left"] + dx, right=b["right"] + dx)


class System:
    def __init__(self, dev, line_cap=True, layout_rule="frozen"):
        self.layout_rule = layout_rule
        self.cs, self.dev = load_charset(), dev
        self.models, cfg0 = [], None
        for p in FROZEN_REC:
            ck = torch.load(os.path.join(ROOT, p), map_location="cpu", weights_only=False)
            cfg0 = cfg0 or ck["config"]
            m = HANDModel(ck["config"], len(self.cs)).to(dev); m.load_state_dict(ck["model"]); m.eval(); self.models.append(m)
        set_canvas(cfg0)
        self.mean = np.array(cfg0["data"]["image_mean"], np.float32)
        self.std = np.array(cfg0["data"]["image_std"], np.float32)
        self.locs = []
        for lp in V2_LOC:
            lck = torch.load(os.path.join(ROOT, lp), map_location="cpu"); set_geometry(**lck.get("geometry", {}))
            n_ = LineCoreNet(n_out=lck.get("n_out", 1)).to(dev); n_.load_state_dict(lck["model"]); self.locs.append(n_)
        if line_cap:
            set_line_cap(V2["d038"]["r_cap"], V2["d038"]["margin"])
        self.cap = {"crops": 0, "max_out_len": 0, "activations": 0, "global_400_hits": 0}
        self.scores, self.last_stream = [], None

    @torch.no_grad()
    def localize(self, rgb):
        """Same as localizer.train.predict on an in-memory image (in_scale 1.0: grey, no resize)."""
        im = Image.fromarray(rgb).convert("L")
        W, H = im.size
        s = GEOM["in_scale"]
        im = im.resize((max(8, int(round(W * s))), max(8, int(round(H * s)))), Image.BILINEAR)
        x = np.asarray(im, np.float32) / 255.0
        Hp, Wp = -(-x.shape[0] // 16) * 16, -(-x.shape[1] // 16) * 16
        X = torch.ones(1, 1, Hp, Wp)
        X[0, 0, :x.shape[0], :x.shape[1]] = torch.from_numpy(x)
        for n_ in self.locs:
            n_.eval()
        p = torch.stack([torch.sigmoid(n_(X.to(self.dev)))[0] for n_ in self.locs]).mean(0).cpu().numpy()
        h, w = int(np.ceil(H * s / 4)), int(np.ceil(W * s / 4))
        return decode(p[:h, :w], H, W, V2_THR)

    def ocr(self, arrs):
        out = []
        for k in range(0, len(arrs), 32):
            ims = [torch.from_numpy((x.astype(np.float32) - self.mean) / self.std).permute(2, 0, 1) for x in arrs[k:k + 32]]
            if not ims:
                continue
            x, hw = pad_images(ims, "line")
            ids = ensemble_decode(self.models, [x.to(self.dev)] * len(self.models), hw, "line")
            out += ["".join(self.cs[t] for t in s) for s in ids]
            if getattr(ensemble_decode, "want_scores", False):
                self.scores += ensemble_decode.last_scores
            self.cap["crops"] += len(ids)
            self.cap["max_out_len"] = max([self.cap["max_out_len"]] + [len(s) for s in ids])
            self.cap["global_400_hits"] += sum(len(s) >= 400 for s in ids)
            self.cap["activations"] += sum(h and len(s) < 400 for h, s in zip(ensemble_decode.hit_cap, ids))
        return out

    def page(self, rgb):
        """Fixed page system on one image -> (text, ordered boxes, line texts)."""
        boxes = self.localize(rgb)
        raw = [dict(b) for b in boxes]
        boxes, _ = ro(raw, rgb.shape[1], rgb.shape[0])
        blocks = ro.last_blocks
        self.scores = []
        txt = self.ocr([crop(rgb, b) for b in boxes])
        s = ""
        for k, t in enumerate(txt):
            s += ("" if k == 0 else ("\n" if blocks[k] == blocks[k - 1] else "")) + t
        if getattr(ensemble_decode, "want_scores", False):              # layout stream of this page (same assignments)
            if self.layout_rule == "frozen":
                self.last_stream = serialize(txt, ro.last_layout if boxes else [], blocks if boxes else [], self.scores)
            else:                                    # same lines / texts / confidences, rule's structure
                pos = {id(b): k for k, b in enumerate(boxes)}
                ix = [pos[id(b)] for b in raw]
                rt, rs, rl_, rb = relayout(raw, [txt[k] for k in ix], [self.scores[k] for k in ix] if self.scores else None,
                                           rgb.shape[1], rgb.shape[0], self.layout_rule)
                self.last_stream = serialize(rt, rl_, rb, rs)
        return s, boxes, txt

    def gt_page(self, rgb, page_text, lines):
        """O1: GT boxes in reference order, reference separators (same rule as page_factorized mode A)."""
        rl = ref_lines(page_text)
        pool = {}
        for k, (t, r) in enumerate(rl):
            pool.setdefault(t, []).append(k)
        order = [pool[l["text"]].pop(0) if pool.get(l["text"]) else 10 ** 6 for l in lines]
        gidx = sorted(range(len(lines)), key=lambda j: order[j])
        self.scores = []
        txt = self.ocr([crop(rgb, lines[j]) for j in gidx])
        if getattr(ensemble_decode, "want_scores", False):              # oracle stream: reference structure, OCR text
            by_ref, sc_ref = [None] * len(rl), [None] * len(rl)
            for t, sc_, j in zip(txt, self.scores, gidx):
                if order[j] < len(rl):
                    by_ref[order[j]], sc_ref[order[j]] = t, sc_
            self.last_stream = oracle_stream(page_text, by_ref, sc_ref)
        regs = [rl[order[j]][1] if order[j] < len(rl) else -1 for j in gidx]
        s = ""
        for k, (t, r) in enumerate(zip(txt, regs)):
            s += ("" if k == 0 else ("\n" if regs[k - 1] == r else "")) + t
        return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="double_dev", choices=["double_dev", "double_train", "double_valid", "double_test",
                                                              "triple_dev", "triple_train", "triple_valid", "triple_test"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--modes", default="O1,O2,D2A,D2B")
    ap.add_argument("--layout-stream", action="store_true",
                    help="D-042: also emit layout-token predictions per mode and score LOER / mAP-CER")
    ap.add_argument("--layout-rule", default="frozen", help="D-043 section-structure rule of the layout stream")
    a = ap.parse_args()
    ensemble_decode.want_scores = a.layout_stream
    modes = a.modes.split(",")
    dev = torch.device("cuda")
    sysm = System(dev, layout_rule=a.layout_rule)
    triple = a.split.startswith("triple")
    from hand_paper_v1.analysis.final_test import require_final_test
    require_final_test(a.split, "triple_page" if triple else "double_page")
    items = triple_items(a.split) if triple else double_items(a.split)
    modes = [{"T3A": "D2A", "T3B": "D2B"}.get(m, m) for m in modes]       # same code paths, triple names in output
    P = {m: [] for m in modes}
    LS = {m: [] for m in modes}                          # layout streams per mode
    LSC = {m: [] for m in modes}
    G = []
    loc = {m: {"tp": 0, "gt": 0, "pred": 0, "count_ok": 0} for m in modes if m != "O1"}
    text_err = {m: {"missing_lines": 0, "extra_lines": 0, "chars_deleted": 0, "chars_inserted": 0, "inversions": 0}
                for m in modes}
    split_log, scale = [], []
    for it in items:
        rgb = np.asarray(Image.open(it["image"]).convert("RGB"))
        W = rgb.shape[1]
        gt_b = [int(x) for x in np.cumsum([pg["width"] for pg in it["pages"]])[:-1]]
        pr_b = gutter_split3(rgb) if triple else [gutter_split(rgb)]
        gt_all = [l for pg in it["pages"] for l in pg["lines"]]
        edges = [0] + pr_b + [W]
        cut = sum(l["left"] < edges[k] or l["right"] > edges[k + 1] for k, pg in enumerate(it["pages"]) for l in pg["lines"])
        cut_chars = sum(len(l["text"]) for k, pg in enumerate(it["pages"]) for l in pg["lines"]
                        if l["left"] < edges[k] or l["right"] > edges[k + 1])
        split_log.append({"spread": it["name"], "gt_split": gt_b, "pred_split": pr_b,
                          "error_px": [p - g for p, g in zip(pr_b, gt_b)], "gt_lines_cut": cut, "chars_cut": cut_chars})
        hs = [l["bottom"] - l["top"] for l in gt_all if l["mode"] == "body"]
        scale.append({"W": rgb.shape[1], "H": rgb.shape[0], "body_line_h_median": float(np.median(hs)) if hs else None})
        G.append(it["text"])
        line_texts = {}
        for m in modes:
            ge = [0] + gt_b + [W]
            if m == "O1":
                s, ls, lsc = "", "", []
                for k, pg in enumerate(it["pages"]):
                    s += sysm.gt_page(rgb[:, ge[k]:ge[k + 1]], pg["text"], [shift(l, -ge[k]) for l in pg["lines"]])
                    if a.layout_stream:
                        ls += sysm.last_stream[0]; lsc += sysm.last_stream[1]
                P[m].append(s)
                if a.layout_stream:
                    LS[m].append(ls); LSC[m].append(lsc)
                continue
            ls, lsc = "", []
            if m == "D2A":
                s, boxes, txt = sysm.page(rgb)
                if a.layout_stream:
                    ls, lsc = sysm.last_stream
            else:
                e = ge if m == "O2" else edges
                s, boxes, txt = "", [], []
                for k in range(len(e) - 1):                  # pages independently, concatenated in document order
                    sk, bk, tk = sysm.page(rgb[:, e[k]:e[k + 1]])
                    s, boxes, txt = s + sk, boxes + [shift(b, e[k]) for b in bk], txt + tk
                    if a.layout_stream:
                        ls += sysm.last_stream[0]; lsc += sysm.last_stream[1]
            P[m].append(s)
            if a.layout_stream:
                if a.layout_rule == "frozen":
                    assert strip_tokens(ls) == s, "layout stream must strip to the frozen text prediction"
                LS[m].append(ls); LSC[m].append(lsc)
            mt = match(boxes, gt_all)
            L = loc[m]; L["tp"] += len(mt); L["gt"] += len(gt_all); L["pred"] += len(boxes); L["count_ok"] += len(boxes) == len(gt_all)
            line_texts[m] = txt
        rtx = [t for t, _ in ref_lines(it["text"])]
        for m, txt in line_texts.items():
            ops = align_lines(txt, rtx)
            E = text_err[m]
            for o, p_, r_ in ops:
                if o == "del":
                    E["missing_lines"] += 1; E["chars_deleted"] += len(rtx[r_])
                elif o == "ins":
                    E["extra_lines"] += 1; E["chars_inserted"] += len(txt[p_])
            rs = [r for o, p, r in ops if o in ("match", "sub")]
            E["inversions"] += sum(1 for x, y in zip(rs, rs[1:]) if y < x)
        print(it["name"], {m: round(editdistance.eval(format_string_for_cer(neutral(P[m][-1]), None),
                                                      format_string_for_cer(neutral(it["text"]), None))
                                    / max(1, len(format_string_for_cer(neutral(it["text"]), None))), 4) for m in modes},
              "split_err", split_log[-1]["error_px"], "cut", cut, flush=True)
    f0 = lambda s: format_string_for_cer(neutral(s), None)
    out = {"split": a.split, "spreads": len(items), "pages": 2 * len(items),
           "source_pages": {it["name"]: it["source_pages"] for it in items},
           "frozen": "PAGE_RECOVERY_V2" if not os.environ.get("HAND_LOCALIZERS") else "PAGE_RECOVERY_V2 + HAND_LOCALIZERS override (D-045)",
           "localizers": V2_LOC, "thr": V2_THR, "recognizers": FROZEN_REC,
           "gutter_rule": f"argmin column mean over [{GUTTER_BAND}, {1 - GUTTER_BAND}] x width",
           "modes": {}, "page_split": {"errors_px": [e for r in split_log for e in r["error_px"]],
                                       "max_abs_error_px": max(abs(e) for r in split_log for e in r["error_px"]),
                                       "gt_lines_cut": sum(r["gt_lines_cut"] for r in split_log),
                                       "chars_cut": sum(r["chars_cut"] for r in split_log), "per_spread": split_log},
           "scale": scale, "line_cap_stats": sysm.cap}
    rename = (lambda m: {"D2A": "T3A", "D2B": "T3B"}.get(m, m)) if triple else (lambda m: m)
    for m in modes:
        r = {**metrics(P[m], G), "sdi_neutral": sdi(P[m], G), "text_level": text_err[m]}
        if m in loc:
            L = loc[m]
            pr, rc = L["tp"] / max(1, L["pred"]), L["tp"] / max(1, L["gt"])
            r["localizer"] = {"precision": pr, "recall": rc, "f1": 2 * pr * rc / max(1e-9, pr + rc),
                              "exact_line_count": L["count_ok"] / len(items), "missed": L["gt"] - L["tp"], "extra": L["pred"] - L["tp"]}
        r["per_spread"] = [{"spread": it["name"], "edits": editdistance.eval(f0(p), f0(g)), "ref_chars": len(f0(g))}
                           for it, p, g in zip(items, P[m], G)]
        if a.layout_stream:
            from hand_paper_v1.metrics.layout import layout_metrics
            r["layout"] = {"rule": a.layout_rule, "note": "D-042/D-043; confidences = ensemble mean softmax prob of the emitted symbol"
                                   + ("; O1 = oracle: reference structure with OCR text" if m == "O1" else ""),
                           "scored": layout_metrics(LS[m], G, LSC[m]), "scores_1": layout_metrics(LS[m], G, None),
                           "stream_text": metrics([strip_tokens(x) for x in LS[m]], G)}
        out["modes"][rename(m)] = r
        print(rename(m), json.dumps({k: v for k, v in r.items() if k != "per_spread"}), flush=True)
    os.makedirs(os.path.join(ROOT, "experiments", "paragraph_recovery", "eval"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "experiments", "paragraph_recovery", "eval", f"{a.name}_{a.split}.json"), "w"), indent=1)
    os.makedirs(os.path.join(ROOT, "outputs", "arxiv_v1_reconstruction", "valid_preds"), exist_ok=True)
    json.dump({"gts": G, **{rename(m): v for m, v in P.items()}}, open(os.path.join(ROOT, "outputs", "arxiv_v1_reconstruction", "valid_preds",
                                                 f"{a.name}_{a.split}.json"), "w"), ensure_ascii=False)
    if a.layout_stream:
        json.dump({"gts": G, **{rename(m): {"layout": LS[m], "scores": LSC[m]} for m in modes}},
                  open(os.path.join(ROOT, "outputs", "arxiv_v1_reconstruction", "valid_preds", f"{a.name}_{a.split}_layout.json"), "w"),
                  ensure_ascii=False)


if __name__ == "__main__":
    main()
