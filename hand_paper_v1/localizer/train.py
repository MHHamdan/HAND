"""Train / evaluate the line-core localiser.

Train on real train_core_doc paragraphs (GT line boxes); select on dev_document (scan-disjoint). Inference uses no
boxes. Metrics: line matching at 2D IoU >= 0.5 (greedy by IoU), recall / precision / F1, line-count accuracy, mean
vertical-centre error, missed / extra lines, by paragraph length.

    CUDA_VISIBLE_DEVICES=1 python -m hand_paper_v1.localizer.train --name loc_v1 --steps 15000
    python -m hand_paper_v1.localizer.train --eval-only outputs/localizer/loc_v1/best.pt --split valid --name loc_v1

Corpus: --config selects the corpus through its `data.dataset` leaf (default: the READ 2016 config, behaviour
unchanged). Paragraph items, GT line boxes and the train_core_doc / dev_document internal splits then come from that
corpus (RIMES_2011: data/RIMES_2011/splits/paragraph_internal_dev_document_holdout.json); the network input is the
grey image / 255 for every corpus. Page-level data (--data pages / mixed) is READ-only.

    python -m hand_paper_v1.localizer.train --config configs/arxiv_v1_rimes2011.yaml --name loc_rimes_s0 \
        --steps 20000 --in-scale 1.0 --core-frac 0.35 --thr 0.7 --seed 0
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from hand_paper_v1.config import DEFAULT as DEFAULT_CONFIG, load_config
from hand_paper_v1.datasets import corpora
from hand_paper_v1.datasets.read2016 import READ2016Level, load_charset
from hand_paper_v1.localizer.model import GEOM, LineCoreNet, core_target, decode, separation_target, set_geometry
from hand_paper_v1.training.provenance import ROOT

OUT = os.path.join(ROOT, "outputs", "localizer")


def load_grey(path, scale=None):
    scale = GEOM["in_scale"] if scale is None else scale
    im = Image.open(path).convert("L")
    W, H = im.size
    im = im.resize((max(8, int(round(W * scale))), max(8, int(round(H * scale)))), Image.BILINEAR)
    return np.asarray(im, np.float32) / 255.0, H, W


CLASSES = {"v": None}                                     # None = one merged class; list = region channels
TRAIN_OPTS = {"sep": False, "degrade": False}             # page recovery M1 / M2 (off = PL0 recipe)


def degrade(x, rng):
    """Page recovery M2 (TRAIN only, layout-preserving): ink fading, smooth background variation, mild bleed-through,
    mild blur. Geometry and labels unchanged."""
    from scipy import ndimage
    if rng.random() < 0.5:                                   # ink fading / contrast reduction
        x = 1 - (1 - x) * rng.uniform(0.35, 0.9)
    if rng.random() < 0.5:                                   # low-frequency background / brightness variation
        g = np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(0.02, 0.08), (6, 6))
        x = x + ndimage.zoom(g, (x.shape[0] / 6, x.shape[1] / 6), order=1)[:x.shape[0], :x.shape[1]]
    if rng.random() < 0.3:                                   # bleed-through: mirrored, blurred, faint
        y = ndimage.gaussian_filter(x[:, ::-1], rng.uniform(1.0, 2.5))
        x = x * (1 - rng.uniform(0.05, 0.18) * (1 - y))
    if rng.random() < 0.2:
        x = ndimage.gaussian_filter(x, rng.uniform(0.5, 1.2))
    return np.clip(x, 0, 1).astype(np.float32)


def augment(item, rng):
    """Random scale 0.8-1.25 (image and boxes), brightness / contrast jitter; optional M2 degradation; returns the
    M1 separation corridor map (zeros when off) as a third value."""
    im = (item["image"] if isinstance(item["image"], Image.Image) else Image.open(item["image"])).convert("L")
    W, H = im.size
    k = rng.uniform(0.8, 1.25)
    W2, H2 = max(16, int(W * k)), max(16, int(H * k))
    im = im.resize((W2, H2), Image.BILINEAR)
    lines = [{key: (v * k if isinstance(v, (int, float)) else v) for key, v in l.items()} for l in item["lines"]]
    x = np.asarray(im.resize((max(8, int(round(W2 * GEOM["in_scale"]))), max(8, int(round(H2 * GEOM["in_scale"])))), Image.BILINEAR),
                   np.float32) / 255.0
    x = np.clip((x - 0.5) * rng.uniform(0.7, 1.3) + 0.5 + rng.uniform(-0.15, 0.15), 0, 1)
    if TRAIN_OPTS["degrade"]:
        x = degrade(x, rng)
    m = core_target(lines, H2, W2, CLASSES["v"])
    sep = separation_target(lines, H2, W2) * (1 - (m if m.ndim == 2 else m.max(0))) if TRAIN_OPTS["sep"] else np.zeros(m.shape[-2:], np.float32)
    return x, m, sep


def batchify(xs, ms, ss=None):
    H = max(x.shape[0] for x in xs); W = max(x.shape[1] for x in xs)
    H, W = -(-H // 16) * 16, -(-W // 16) * 16
    X = torch.ones(len(xs), 1, H, W)
    h, w = H // 4, W // 4
    C = ms[0].shape[0] if ms[0].ndim == 3 else None
    M = torch.zeros(len(xs), *((C,) if C else ()), h, w)
    V = torch.zeros(len(xs), h, w)
    S = torch.zeros(len(xs), h, w)
    for i, (x, m) in enumerate(zip(xs, ms)):
        if ss is not None:
            sp = ss[i][:h, :w]
            S[i, :sp.shape[0], :sp.shape[1]] = torch.from_numpy(np.ascontiguousarray(sp))
        X[i, 0, :x.shape[0], :x.shape[1]] = torch.from_numpy(x)
        m = m[..., :h, :w]
        M[i, ..., :m.shape[-2], :m.shape[-1]] = torch.from_numpy(np.ascontiguousarray(m))
        V[i, :min(h, -(-x.shape[0] // 4)), :min(w, -(-x.shape[1] // 4))] = 1
    return (X, M, V, S) if ss is not None else (X, M, V)


def iou(a, b):
    ih = max(0, min(a["bottom"], b["bottom"]) - max(a["top"], b["top"]))
    iw = max(0, min(a["right"], b["right"]) - max(a["left"], b["left"]))
    inter = ih * iw
    ua = (a["bottom"] - a["top"]) * (a["right"] - a["left"]) + (b["bottom"] - b["top"]) * (b["right"] - b["left"]) - inter
    return inter / max(1, ua)


def match(pred, gt, thr=0.5):
    pairs = sorted(((iou(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt)), reverse=True)
    up, ug, m = set(), set(), []
    for v, i, j in pairs:
        if v < thr:
            break
        if i in up or j in ug:
            continue
        up.add(i); ug.add(j); m.append((i, j, v))
    return m


@torch.no_grad()
def predict(net, items, dev, thr=0.5, split_ratio=None):
    """net: one LineCoreNet or a list (probability maps averaged: localiser ensemble)."""
    nets = net if isinstance(net, (list, tuple)) else [net]
    for n_ in nets:
        n_.eval()
    out = []
    for it in items:
        x, H, W = load_grey(it["image"])
        Hp, Wp = -(-x.shape[0] // 16) * 16, -(-x.shape[1] // 16) * 16
        X = torch.ones(1, 1, Hp, Wp)
        X[0, 0, :x.shape[0], :x.shape[1]] = torch.from_numpy(x)
        p = torch.stack([torch.sigmoid(n_(X.to(dev)))[0] for n_ in nets]).mean(0).cpu().numpy()
        if p.ndim == 3:
            h, w = int(np.ceil(H * GEOM["in_scale"] / 4)), int(np.ceil(W * GEOM["in_scale"] / 4))
            out.append(decode(p[:, :h, :w], H, W, thr, split_ratio=split_ratio))
            continue
        h, w = int(np.ceil(H * GEOM["in_scale"] / 4)), int(np.ceil(W * GEOM["in_scale"] / 4))
        out.append(decode(p[:h, :w], H, W, thr, split_ratio=split_ratio))
    for n_ in nets:
        n_.train()
    return out


def evaluate(net, items, dev, thr=0.5, split_ratio=None):
    preds = predict(net, items, dev, thr, split_ratio)
    tp = fp = fn = 0
    cnt_ok, cerr = 0, []
    buckets = {}
    for it, pb in zip(items, preds):
        gt = it["lines"]
        m = match(pb, gt)
        tp += len(m); fp += len(pb) - len(m); fn += len(gt) - len(m)
        cnt_ok += len(pb) == len(gt)
        for i, j, _ in m:
            cerr.append(abs((pb[i]["top"] + pb[i]["bottom"]) / 2 - (gt[j]["top"] + gt[j]["bottom"]) / 2))
        n = len(gt)
        bk = "1" if n == 1 else "2" if n == 2 else "3-5" if n <= 5 else "6-10" if n <= 10 else ">10"
        b = buckets.setdefault(bk, {"n": 0, "count_ok": 0, "tp": 0, "gt": 0, "pred": 0})
        b["n"] += 1; b["count_ok"] += len(pb) == len(gt); b["tp"] += len(m); b["gt"] += n; b["pred"] += len(pb)
    tax = {"empty_fp": 0, "merge_within": 0, "merge_across": 0, "fragment": 0}
    mode_tot, mode_hit = {}, {}
    for it, pb in zip(items, preds):
        gt = it["lines"]
        m = match(pb, gt)
        mp, mg = {i for i, _, _ in m}, {j for _, j, _ in m}
        for j, l in enumerate(gt):
            md = l.get("mode", "line")
            mode_tot[md] = mode_tot.get(md, 0) + 1
            mode_hit[md] = mode_hit.get(md, 0) + (j in mg)
        for i, p in enumerate(pb):
            if i in mp:
                continue
            ov = [j for j, l in enumerate(gt) if min(p["bottom"], l["bottom"]) - max(p["top"], l["top"]) > 0.3 * (l["bottom"] - l["top"])
                  and min(p["right"], l["right"]) - max(p["left"], l["left"]) > 0]
            modes = {gt[j].get("mode") for j in ov}
            tax["empty_fp" if not ov else "merge_across" if len(ov) >= 2 and len(modes) >= 2 else
                "merge_within" if len(ov) >= 2 else "fragment"] += 1
    rec, prec = tp / max(1, tp + fn), tp / max(1, tp + fp)
    return {"recall": rec, "precision": prec, "f1": 2 * rec * prec / max(1e-9, rec + prec),
            "count_acc": cnt_ok / len(items), "missed": fn, "extra": fp, "centre_err_px": float(np.mean(cerr)) if cerr else None,
            "taxonomy": tax, "recall_by_mode": {k: mode_hit[k] / mode_tot[k] for k in mode_tot},
            "missed_by_mode": {k: mode_tot[k] - mode_hit[k] for k in mode_tot},
            "by_lines": {k: {"count_acc": v["count_ok"] / v["n"], "recall": v["tp"] / max(1, v["gt"]),
                             "precision": v["tp"] / max(1, v["pred"]), "n": v["n"]} for k, v in buckets.items()}}, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-only", default=None)
    ap.add_argument("--split", default="dev_document")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--data", default="paragraphs", choices=["paragraphs", "pages", "mixed"])
    ap.add_argument("--init", default=None, help="initialise from a localiser checkpoint (matching tensors only)")
    ap.add_argument("--classes", default="merged", choices=["merged", "region"])
    ap.add_argument("--batch-size-pages", type=int, default=2)
    ap.add_argument("--core-frac", type=float, default=None)
    ap.add_argument("--in-scale", type=float, default=None)
    ap.add_argument("--sep-weight", type=float, default=0.0, help="M1: extra BCE weight on inter-instance corridors")
    ap.add_argument("--degrade", action="store_true", help="M2: full-page degradation augmentation")
    ap.add_argument("--p-syn", type=float, default=0.0,
                    help="D-045: probability that a batch element is a synthetic page (localizer/synthetic_pages.py, "
                         "composed from page_train line crops); 0 = off (real pages only, identical to before)")
    ap.add_argument("--config", default=DEFAULT_CONFIG,
                    help="D-054: corpus config (its data.dataset selects the paragraph items); default READ 2016")
    a = ap.parse_args()
    TRAIN_OPTS.update(sep=a.sep_weight > 0, degrade=a.degrade)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    cfg, _ = load_config(a.config)
    cs = load_charset(cfg)
    dataset = corpora.dataset_of(cfg)
    assert dataset == corpora.DEFAULT_DATASET or (a.data == "paragraphs" and a.classes == "merged" and not a.p_syn), \
        "page-level / region-aware localiser data is READ-only"
    dev = torch.device("cuda")
    set_geometry(a.core_frac, a.in_scale)
    from hand_paper_v1.localizer.pages import MODES, page_items
    CLASSES["v"] = list(MODES) if a.classes == "region" else None
    net = LineCoreNet(n_out=len(MODES) if a.classes == "region" else 1).to(dev)
    if a.eval_only:
        ck = torch.load(a.eval_only, map_location="cpu")
        set_geometry(**ck.get("geometry", {}))
        net = LineCoreNet(n_out=ck.get("n_out", 1)).to(dev)
        net.load_state_dict(ck["model"])
        from hand_paper_v1.analysis.final_test import require_final_test
        require_final_test(a.split, "paragraph")
        items = page_items(a.split) if a.split.startswith("page_") else READ2016Level("paragraph", a.split, cfg, cs).items
        r, _ = evaluate(net, items, dev, a.thr)
        r["dataset"] = dataset
        print(json.dumps(r, indent=1))
        os.makedirs(os.path.join(ROOT, "experiments", "paragraph_recovery", "eval"), exist_ok=True)
        json.dump(r, open(os.path.join(ROOT, "experiments", "paragraph_recovery", "eval", f"localizer_{a.name}_{a.split}.json"), "w"), indent=1)
        return
    para_train = None
    if a.data in ("pages", "mixed"):
        train, val = page_items("page_train"), page_items("page_dev")
        a.batch = a.batch_size_pages
        if a.data == "mixed":                          # 50 % pages, 50 % train_core_doc paragraphs (merged class)
            para_train = READ2016Level("paragraph", "train_core_doc", cfg, cs).items
    else:
        train = READ2016Level("paragraph", "train_core_doc", cfg, cs).items
        val = READ2016Level("paragraph", "dev_document", cfg, cs).items
    if a.init:
        sd = torch.load(a.init, map_location="cpu")["model"]
        own = net.state_dict()
        own.update({k: v for k, v in sd.items() if k in own and own[k].shape == v.shape})
        net.load_state_dict(own)
    os.makedirs(os.path.join(OUT, a.name), exist_ok=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    rng = random.Random(a.seed)
    syn = None
    if a.p_syn > 0:
        assert a.data == "pages", "--p-syn needs --data pages"
        from hand_paper_v1.localizer.synthetic_pages import SyntheticPages
        syn, syn_rng = SyntheticPages(train), random.Random(10_000 + a.seed)
    best, log, t0 = None, [], time.time()
    for step in range(1, a.steps + 1):
        pool = (lambda: rng.choice(para_train) if rng.random() < 0.5 else rng.choice(train)) if para_train else (lambda: rng.choice(train))
        if syn is not None:
            real_pool = pool
            pool = lambda: syn.sample(syn_rng) if syn_rng.random() < a.p_syn else real_pool()
        xs, ms, ss = zip(*[augment(pool(), rng) for _ in range(a.batch)])
        X, M, V, S = batchify(xs, ms, ss)
        X, M, V, S = X.to(dev), M.to(dev), V.to(dev), S.to(dev)
        logit = net(X)[..., :M.shape[-2], :M.shape[-1]]
        Vb = V[:, None] if M.ndim == 4 else V
        Wb = Vb * (1 + a.sep_weight * (S[:, None] if M.ndim == 4 else S))     # M1 corridor weighting (1 when off)
        bce = (F.binary_cross_entropy_with_logits(logit, M, reduction="none") * Wb).sum() / (Vb.sum() * (M.shape[1] if M.ndim == 4 else 1))
        p = torch.sigmoid(logit) * Vb
        dice = 1 - (2 * (p * M).sum() + 1) / (p.sum() + M.sum() + 1)
        loss = bce + dice
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % a.eval_every == 0 or step == a.steps:
            r, _ = evaluate(net, val, dev, a.thr)
            r.update({"step": step, "loss": float(loss), "wall_s": time.time() - t0})
            log.append(r)
            print(json.dumps({k: r[k] for k in ("step", "loss", "recall", "precision", "f1", "count_acc", "missed", "extra",
                                                 "taxonomy", "recall_by_mode")}), flush=True)
            key = (r["f1"], r["count_acc"])
            if best is None or key > best[0]:
                best = (key, step)
                torch.save({"model": net.state_dict(), "step": step, "val": r, "geometry": dict(GEOM),
                            "n_out": net.n_out, "classes": CLASSES["v"], "sep_weight": a.sep_weight, "degrade": a.degrade, "p_syn": a.p_syn,
                            "dataset": dataset, "seed": a.seed, "thr": a.thr},
                           os.path.join(OUT, a.name, "best.pt"))
    json.dump({"log": log, "best_step": best[1], "dataset": dataset, "args": vars(a)}, open(os.path.join(OUT, a.name, "log.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
