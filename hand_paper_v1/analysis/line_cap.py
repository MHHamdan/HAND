"""Crop-dependent line decoding cap (inference safeguard).

A merged multi-line crop can otherwise decode up to the global 400-token cap. The rule is derived from TRAIN geometry only: r = reference characters / W_f, where W_f is the encoded feature width
of the crop after the line canvas fit (192 x 768, aspect-preserving downscale), W_f = ceil(w / 8).

  --stats   TRAIN r distribution (official train lines, 150 dpi; page_train GT-box crops, page-pipeline geometry)
  --audit   normal lines (official line valid, page_dev GT crops, page_train GT crops): cap activations,
            truncations, CER with / without the cap
  --stress  TRAIN merged-crop stress test: union crops of two GT lines (adjacent body, body + annotation, short
            lines) through the line recogniser, 400-token cap vs the crop-dependent cap

    python -m hand_paper_v1.analysis.line_cap --stats
"""
import argparse
import json
import math
import os
import random

import numpy as np
import torch
from PIL import Image

from hand_paper_v1.training.provenance import ROOT

CANVAS = (192, 768)
R_CAP, MARGIN = 0.95, 15         # derived from --stats (TRAIN only)
OUT = os.path.join(ROOT, "experiments", "paragraph_recovery", "eval")


def fitted(h, w):
    if h <= CANVAS[0] and w <= CANVAS[1]:
        return h, w
    r = min(CANVAS[0] / h, CANVAS[1] / w)
    return max(1, int(h * r)), max(1, int(w * r))


def wf(h, w):
    return math.ceil(fitted(h, w)[1] / 8)


def page_crop_hw(l, W, H):
    t0, t1 = max(0, int(l["top"])), min(H, max(int(l["bottom"]), int(l["top"]) + 2))
    c0, c1 = max(0, int(l["left"])), min(W, max(int(l["right"]) + 24, int(l["left"]) + 2))
    return t1 - t0, c1 - c0


def train_ratios():
    from hand_paper_v1.config import load_config
    from hand_paper_v1.datasets.read2016 import READ2016Level, load_charset
    from hand_paper_v1.localizer.pages import page_items
    cfg, _ = load_config()
    out = {"train_lines": [], "page_train_crops": []}
    for it in READ2016Level("line", "train", cfg, load_charset()).items:
        b = it["box"]                                   # 300-dpi box -> 150-dpi crop (no right margin: conservative)
        h, w = max(1, (b["bottom"] - b["top"]) // 2), max(1, (b["right"] - b["left"]) // 2)
        out["train_lines"].append((len(it["text"]), wf(h, w), h, w))
    for it in page_items("page_train"):
        W, H = Image.open(it["image"]).size
        for l in it["lines"]:
            h, w = page_crop_hw(l, W, H)
            out["page_train_crops"].append((len(l["text"]), wf(h, w), h, w))
    return out


def summary(rows):
    r = np.array([n / max(1, f) for n, f, _, _ in rows])
    n = np.array([n for n, _, _, _ in rows])
    return {"n": len(rows), "r_q50": float(np.quantile(r, .5)), "r_q99": float(np.quantile(r, .99)),
            "r_q999": float(np.quantile(r, .999)), "r_max": float(r.max()), "max_chars": int(n.max()),
            "wf_max": int(max(f for _, f, _, _ in rows))}


def cap_of(f):
    return min(400, math.ceil(R_CAP * f) + MARGIN)


def load_rec():
    from hand_paper_v1.analysis.page_error_impact import REC
    from hand_paper_v1.datasets.read2016 import load_charset, set_canvas
    from hand_paper_v1.models.hand import HANDModel
    cs, dev = load_charset(), torch.device("cuda")
    models, cfg0 = [], None
    for p in REC:
        ck = torch.load(os.path.join(ROOT, p), map_location="cpu", weights_only=False)
        cfg0 = cfg0 or ck["config"]
        m = HANDModel(ck["config"], len(cs)).to(dev); m.load_state_dict(ck["model"]); m.eval(); models.append(m)
    set_canvas(cfg0)
    mean, std = np.array(cfg0["data"]["image_mean"], np.float32), np.array(cfg0["data"]["image_std"], np.float32)
    return models, cs, dev, mean, std


def run_ocr(models, cs, dev, mean, std, arrs, capped):
    """-> list of (text, hit_cap, W_f) for uint8 HxWx3 crops."""
    from hand_paper_v1.analysis.line_ensemble import ensemble_decode, set_line_cap
    from hand_paper_v1.datasets.read2016 import pad_images
    set_line_cap(R_CAP if capped else None, MARGIN)
    out = []
    for s in range(0, len(arrs), 32):
        ims = [torch.from_numpy((x.astype(np.float32) - mean) / std).permute(2, 0, 1) for x in arrs[s:s + 32]]
        x, hw = pad_images(ims, "line")
        ids = ensemble_decode(models, [x.to(dev)] * len(models), hw, "line")
        out += [("".join(cs[i] for i in t), hc, math.ceil(int(h_w[1]) / 8))
                for t, hc, h_w in zip(ids, ensemble_decode.hit_cap, hw)]
    set_line_cap(None, None)
    return out


def page_crop(img, l):
    from hand_paper_v1.analysis.factorized_pipeline import crop
    return crop(img, l)


def normal_sets():
    """Normal single lines (no test): official line valid (dataset crops) + page_dev / page_train GT-box crops."""
    from hand_paper_v1.config import load_config
    from hand_paper_v1.datasets.read2016 import READ2016Level, load_charset
    from hand_paper_v1.localizer.pages import page_items
    cfg, _ = load_config()
    cs = load_charset()
    sets = {}
    ds = READ2016Level("line", "valid", cfg, cs)
    sets["line_valid"] = [(ds[i]["image"], ds[i]["text"]) for i in range(len(ds))]
    for sp, k in (("page_dev", None), ("page_train", 60)):
        its = page_items(sp)
        if k:
            its = random.Random(0).sample(its, k)
        rows = []
        for it in its:
            img = np.asarray(Image.open(it["image"]).convert("RGB"))
            rows += [(page_crop(img, l), l["text"]) for l in it["lines"]]
        sets[f"{sp}_gt_crops"] = rows
    return sets


def ocr_tensors(models, cs, dev, ims, capped):
    from hand_paper_v1.analysis.line_ensemble import ensemble_decode, set_line_cap
    from hand_paper_v1.datasets.read2016 import pad_images
    set_line_cap(R_CAP if capped else None, MARGIN)
    out = []
    for s in range(0, len(ims), 32):
        x, hw = pad_images(ims[s:s + 32], "line")
        ids = ensemble_decode(models, [x.to(dev)] * len(models), hw, "line")
        out += [("".join(cs[i] for i in t), hc, math.ceil(int(h_w[1]) / 8))
                for t, hc, h_w in zip(ids, ensemble_decode.hit_cap, hw)]
    set_line_cap(None, None)
    return out


def audit():
    from hand_paper_v1.metrics.text import text_metrics
    models, cs, dev, mean, std = load_rec()
    res = {}
    for name, rows in normal_sets().items():
        G = [t for _, t in rows]
        if name == "line_valid":
            ims = [im for im, _ in rows]
            base, capd = ocr_tensors(models, cs, dev, ims, False), ocr_tensors(models, cs, dev, ims, True)
        else:
            arrs = [a for a, _ in rows]
            base, capd = run_ocr(models, cs, dev, mean, std, arrs, False), run_ocr(models, cs, dev, mean, std, arrs, True)
        caps = [cap_of(f) for _, _, f in capd]
        m0, m1 = text_metrics([t for t, _, _ in base], G), text_metrics([t for t, _, _ in capd], G)
        res[name] = {"lines": len(rows), "cer_400": m0["cer_dan"], "wer_400": m0["wer_dan"], "cer_d038": m1["cer_dan"],
                     "wer_d038": m1["wer_dan"], "d038_activations": sum(h for _, h, _ in capd),
                     "outputs_changed": sum(a[0] != b[0] for a, b in zip(base, capd)),
                     "global_cap_hits_400": sum(h for _, h, _ in base),
                     "max_ref_len": max(len(g) for g in G), "max_ref_over_wf": max(len(g) / f for g, (_, _, f) in zip(G, capd)),
                     "min_ref_headroom": min(c - len(g) for g, c in zip(G, caps)),
                     "cap_min": min(caps), "cap_median": float(np.median(caps)), "cap_max": max(caps),
                     "max_out_len_400": max(len(t) for t, _, _ in base),
                     "max_out_over_cap_400": max(len(t) / c for (t, _, _), c in zip(base, caps))}
        print(name, json.dumps(res[name]), flush=True)
    json.dump({"r_cap": R_CAP, "margin": MARGIN, "sets": res}, open(os.path.join(OUT, "d038_audit.json"), "w"), indent=1)


def stress_pairs(seed=0, per_kind=250):
    """TRAIN page pairs whose union crop is what a merge error produces."""
    from hand_paper_v1.localizer.pages import page_items
    rng = random.Random(seed)
    pairs = {"body_adjacent": [], "body_annotation": [], "short_lines": []}
    for it in page_items("page_train"):
        ls = it["lines"]
        if len(ls) < 2:
            continue
        medw = float(np.median([l["right"] - l["left"] for l in ls]))
        yc = lambda l: (l["top"] + l["bottom"]) / 2
        hh = lambda l: l["bottom"] - l["top"]
        hov = lambda a, b: min(a["right"], b["right"]) - max(a["left"], b["left"])
        for i, a in enumerate(ls):
            for j, b in enumerate(ls):
                if j <= i:
                    continue
                dy = abs(yc(a) - yc(b)) / max(1, 0.5 * (hh(a) + hh(b)))
                gap = max(a["left"], b["left"]) - min(a["right"], b["right"])
                if a["mode"] == b["mode"] == "body" and j == i + 1 and dy < 1.6 and hov(a, b) > 0:
                    pairs["body_adjacent"].append((it, a, b))
                elif {a["mode"], b["mode"]} == {"body", "annotation"} and dy < 1.6 and gap < 2 * max(hh(a), hh(b)):
                    pairs["body_annotation"].append((it, a, b))
                elif (max(a["right"] - a["left"], b["right"] - b["left"]) < 0.35 * medw and dy < 1.6
                      and gap < 2 * max(hh(a), hh(b))):
                    pairs["short_lines"].append((it, a, b))
    return {k: rng.sample(v, min(per_kind, len(v))) for k, v in pairs.items()}


def stress_full(seed=0):
    """Wide TRAIN stress set: every adjacent body pair, every body + annotation and short-line pair, vertical triples
    of consecutive body lines, and the same unions degraded (ink fade x0.5). One 400-cap decode per crop; the crop cap is
    applied exactly by truncation (greedy decoding: a capped decode is the prefix of the uncapped one), verified by
    a real capped decode on every crop the cap would change."""
    from hand_paper_v1.localizer.pages import page_items
    pairs = stress_pairs(seed, per_kind=10 ** 9)
    trip = []
    for it in page_items("page_train"):
        bd = [l for l in it["lines"] if l["mode"] == "body"]
        trip += [(it, bd[k], bd[k + 1], bd[k + 2]) for k in range(len(bd) - 2)]
    sets = {**{k: [(it, (a, b)) for it, a, b in v] for k, v in pairs.items()},
            "body_triple": [(t[0], t[1:]) for t in trip]}
    return sets


def stress_wide():
    import Levenshtein
    models, cs, dev, mean, std = load_rec()
    res, examples = {}, []
    for kind, rows in stress_full().items():
        for fade in (False, True):
            arrs, refs, imgs = [], [], {}
            for it, ls in rows:
                if it["image"] not in imgs:
                    imgs = {it["image"]: np.asarray(Image.open(it["image"]).convert("RGB"))}
                u = {"top": min(l["top"] for l in ls), "bottom": max(l["bottom"] for l in ls),
                     "left": min(l["left"] for l in ls), "right": max(l["right"] for l in ls)}
                c = page_crop(imgs[it["image"]], u)
                if fade:
                    c = (255 - (255 - c.astype(np.float32)) * 0.5).astype(np.uint8)
                arrs.append(c)
                refs.append(" ".join(l["text"] for l in sorted(ls, key=lambda l: (l["top"] + l["bottom"]) / 2)))
            out = run_ocr(models, cs, dev, mean, std, arrs, False)
            caps = [cap_of(f) for _, _, f in out]
            capd = [t[:c] for (t, _, _), c in zip(out, caps)]
            changed = [i for i, ((t, _, _), c) in enumerate(zip(out, caps)) if len(t) > c]
            if changed:                                   # verify the truncation equivalence with real capped decodes
                real = run_ocr(models, cs, dev, mean, std, [arrs[i] for i in changed], True)
                assert all(r[0] == capd[i] for r, i in zip(real, changed)), "capped decode != truncated prefix"
            R = np.array([len(x) for x in refs])
            r = {}
            for tag, texts in (("cap400", [t for t, _, _ in out]), ("d038", capd)):
                L = np.array([len(t) for t in texts])
                ins = [sum(op[0] == "insert" for op in Levenshtein.editops(ref, t)) for t, ref in zip(texts, refs)]
                run = (L > 1.5 * R + 20)
                r[tag] = {"n": len(texts), "out_len_mean": float(L.mean()), "out_len_max": int(L.max()),
                          "ref_len_mean": float(R.mean()), "rep_rate_mean": float(np.mean([rep_rate(t) for t in texts])),
                          "runaways": int(run.sum()), "runaway_rate": float(run.mean()),
                          "hit_400": int((L >= 400).sum()), "insertions": int(sum(ins)),
                          "insertions_per_ref_char": float(sum(ins) / R.sum()),
                          "max_out_over_wf": float(max(len(t) / f for t, (_, _, f) in zip(texts, out)))}
            r["d038_activations"] = len(changed)
            res[f"{kind}{'_faded' if fade else ''}"] = r
            for i in sorted(range(len(out)), key=lambda i: -len(out[i][0]))[:2]:
                examples.append({"kind": kind, "fade": fade, "ref": refs[i], "len400": len(out[i][0]),
                                 "out400": out[i][0][:160], "cap": caps[i]})
            print(kind, fade, json.dumps(r), flush=True)
    json.dump({"r_cap": R_CAP, "margin": MARGIN, "kinds": res, "examples": examples},
              open(os.path.join(OUT, "d038_stress_wide.json"), "w"), indent=1, ensure_ascii=False)


def extra_sets(seed=0, n_syn=1500):
    """Non-memorised / misaligned merged crops (TRAIN-side only):
      straddle      TRAIN page box of one line height centred on the gap between two adjacent body lines
                    (half of each line: what a vertically offset predicted box gives)
      straddle_tall the same box 1.5 line heights tall
      pl0_merged    the actual PL0 x3 @ 0.9 predicted boxes that cover >= 2 GT lines on page_train / page_dev
      synthetic_2 / synthetic_3   rendered 2- / 3-line synthetic paragraphs (train texts, synthetic fonts:
                    images the recogniser never saw)"""
    from hand_paper_v1.config import load_config
    from hand_paper_v1.datasets.read2016 import synthetic_factory
    from hand_paper_v1.localizer.pages import page_items
    from hand_paper_v1.analysis.page_error_impact import BASE_LOC, covers
    from hand_paper_v1.localizer.model import LineCoreNet, set_geometry
    from hand_paper_v1.localizer.train import predict
    out = {"straddle": [], "straddle_tall": [], "pl0_merged": []}
    for it, a, b in stress_pairs(seed, per_kind=10 ** 9)["body_adjacent"]:
        first, second = sorted((a, b), key=lambda l: l["top"])
        mid = (first["bottom"] + second["top"]) / 2
        hh = 0.5 * ((first["bottom"] - first["top"]) + (second["bottom"] - second["top"]))
        for key, k in (("straddle", 0.5), ("straddle_tall", 0.75)):
            out[key].append((it, {"top": mid - k * hh, "bottom": mid + k * hh, "left": min(a["left"], b["left"]),
                                  "right": max(a["right"], b["right"])}, first["text"] + " " + second["text"]))
    dev = torch.device("cuda")
    locs = []
    for lp in BASE_LOC:
        lck = torch.load(lp, map_location="cpu"); set_geometry(**lck.get("geometry", {}))
        n_ = LineCoreNet(n_out=lck.get("n_out", 1)).to(dev); n_.load_state_dict(lck["model"]); locs.append(n_)
    for sp in ("page_train", "page_dev"):
        items = page_items(sp)
        for it, pb in zip(items, predict(locs, items, dev, 0.9)):
            for p in pb:
                ls = [l for l in it["lines"] if covers(p, l)]
                if len(ls) >= 2:
                    out["pl0_merged"].append((it, p, " ".join(l["text"] for l in sorted(ls, key=lambda l: l["top"]))))
    cfg, _ = load_config()
    gen = synthetic_factory(cfg, seed)()
    gen.rng = random.Random(seed)
    for k in (2, 3):
        gen.max_lines = k
        rows = []
        for _ in range(n_syn):
            img, text = gen.sample("paragraph")
            rows.append((img, text.replace("\n", " ")))
        out[f"synthetic_{k}"] = rows
    return out


def stress_extra():
    import Levenshtein
    models, cs, dev, mean, std = load_rec()
    res, examples = {}, []
    for kind, rows in extra_sets().items():
        arrs, refs, imgs = [], [], {}
        for row in rows:
            if kind.startswith("synthetic"):
                arrs.append(np.ascontiguousarray(row[0][..., :3]) if row[0].ndim == 3 else np.stack([row[0]] * 3, -1))
                refs.append(row[1]); continue
            it, box, ref = row
            if it["image"] not in imgs:
                imgs = {it["image"]: np.asarray(Image.open(it["image"]).convert("RGB"))}
            arrs.append(page_crop(imgs[it["image"]], box)); refs.append(ref)
        out = run_ocr(models, cs, dev, mean, std, arrs, False)
        caps = [cap_of(f) for _, _, f in out]
        capd = [t[:c] for (t, _, _), c in zip(out, caps)]
        changed = [i for i, ((t, _, _), c) in enumerate(zip(out, caps)) if len(t) > c]
        if changed:
            real = run_ocr(models, cs, dev, mean, std, [arrs[i] for i in changed], True)
            assert all(r[0] == capd[i] for r, i in zip(real, changed)), "capped decode != truncated prefix"
        R = np.array([len(x) for x in refs])
        r = {}
        for tag, texts in (("cap400", [t for t, _, _ in out]), ("d038", capd)):
            L = np.array([len(t) for t in texts])
            ins = [sum(op[0] == "insert" for op in Levenshtein.editops(ref, t)) for t, ref in zip(texts, refs)]
            run = (L > 1.5 * R + 20)
            r[tag] = {"n": len(texts), "out_len_mean": float(L.mean()), "out_len_max": int(L.max()),
                      "ref_len_mean": float(R.mean()), "rep_rate_mean": float(np.mean([rep_rate(t) for t in texts])),
                      "runaways": int(run.sum()), "runaway_rate": float(run.mean()), "hit_400": int((L >= 400).sum()),
                      "insertions": int(sum(ins)), "insertions_per_ref_char": float(sum(ins) / R.sum()),
                      "max_out_over_wf": float(max(len(t) / f for t, (_, _, f) in zip(texts, out)))}
        r["d038_activations"] = len(changed)
        res[kind] = r
        for i in sorted(range(len(out)), key=lambda i: -len(out[i][0]))[:3]:
            examples.append({"kind": kind, "ref": refs[i], "len400": len(out[i][0]), "out400": out[i][0][:160], "cap": caps[i]})
        print(kind, json.dumps(r), flush=True)
    json.dump({"r_cap": R_CAP, "margin": MARGIN, "kinds": res, "examples": examples},
              open(os.path.join(OUT, "d038_stress_extra.json"), "w"), indent=1, ensure_ascii=False)


def rep_rate(s, n=4):
    g = [s[k:k + n] for k in range(len(s) - n + 1)]
    return 1 - len(set(g)) / len(g) if g else 0.0


def stress():
    import Levenshtein
    models, cs, dev, mean, std = load_rec()
    res, examples = {}, []
    for kind, pairs in stress_pairs().items():
        arrs, refs, imgs = [], [], {}
        for it, a, b in pairs:
            if it["image"] not in imgs:
                imgs = {it["image"]: np.asarray(Image.open(it["image"]).convert("RGB"))}
            u = {"top": min(a["top"], b["top"]), "bottom": max(a["bottom"], b["bottom"]),
                 "left": min(a["left"], b["left"]), "right": max(a["right"], b["right"])}
            first, second = sorted((a, b), key=lambda l: (l["top"] + l["bottom"]) / 2)
            arrs.append(page_crop(imgs[it["image"]], u)); refs.append(first["text"] + " " + second["text"])
        r = {}
        for tag, capped in (("cap400", False), ("d038", True)):
            out = run_ocr(models, cs, dev, mean, std, arrs, capped)
            L = np.array([len(t) for t, _, _ in out]); R = np.array([len(x) for x in refs])
            ins = [sum(op[0] == "insert" for op in Levenshtein.editops(ref, t)) for (t, _, _), ref in zip(out, refs)]
            runaway = (L > 1.5 * R + 20)
            r[tag] = {"n": len(out), "out_len_mean": float(L.mean()), "out_len_max": int(L.max()),
                      "ref_len_mean": float(R.mean()), "ref_len_max": int(R.max()),
                      "rep_rate_mean": float(np.mean([rep_rate(t) for t, _, _ in out])),
                      "runaway_rate": float(runaway.mean()), "runaways": int(runaway.sum()),
                      "cap_hits": int(sum(h for _, h, _ in out)), "insertions": int(sum(ins)),
                      "insertions_per_ref_char": float(sum(ins) / R.sum()),
                      "max_out_over_wf": float(max(len(t) / f for t, _, f in out))}
            if tag == "cap400":
                for k in np.argsort(-L)[:3]:
                    examples.append({"kind": kind, "ref": refs[k], "out400": out[k][0][:200], "len400": int(L[k])})
        res[kind] = r
        print(kind, json.dumps(r), flush=True)
    json.dump({"r_cap": R_CAP, "margin": MARGIN, "kinds": res, "examples": examples},
              open(os.path.join(OUT, "d038_stress.json"), "w"), indent=1, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--stress", action="store_true")
    ap.add_argument("--stress-wide", action="store_true")
    ap.add_argument("--stress-extra", action="store_true")
    a = ap.parse_args()
    if a.stress_extra:
        stress_extra()
    if a.stress_wide:
        stress_wide()
    if a.stats:
        rows = train_ratios()
        s = {k: summary(v) for k, v in rows.items()}
        print(json.dumps(s, indent=1))
        os.makedirs(OUT, exist_ok=True)
        json.dump(s, open(os.path.join(OUT, "d038_train_stats.json"), "w"), indent=1)
    if a.audit:
        audit()
    if a.stress:
        stress()


if __name__ == "__main__":
    main()
