"""mT5 noisy-channel rescoring.

A text-only mT5 corrector does not know *which* OCR characters are wrong. Here the image re-enters the decision: candidates are
proposed by the OCR recognizer (N-best beam) and by an mT5 corrector (N-best beam), and each candidate y is scored by

    S(y) = λ · log p_OCR(y | image) + (1 − λ) · log p_mT5(y | OCR top-1)

with the **out-of-fold** recognizer that produced the line's OCR (R_A for fold-B lines, R_B for fold-A lines; the main
recognizer was trained on these TRAIN lines and must not be used). λ is chosen by 2-fold cross-fitting over mT5-dev scans (each half
scored with the λ tuned on the other half); results are reported cross-fitted. Baselines kept separate: copy
(OCR top-1), λ = 1 (recognizer N-best rescoring alone, no mT5), oracle (best candidate).

    python -m hand_paper_v1.postprocess.mt5_tune cands --proposer D1_s0 --scorer D1_s0 --tag T1_D1
    python -m hand_paper_v1.postprocess.mt5_tune select --tag T1_D1
"""
import argparse
import json
import os

import numpy as np
import torch

from hand_paper_v1.postprocess.mt5_recovery import CK, OOF_CKPT, OUT, _load, correction_metrics, split_rows
from hand_paper_v1.training.provenance import ROOT

TUNE = os.path.join(OUT, "tune")


@torch.no_grad()
def ocr_nbest(model, image, hw, n, cap=120, alpha=0.6):
    """N-best beam of the HAND line recognizer for one image -> list of token-id lists (best first)."""
    from hand_paper_v1.models.hierarchical_fusion import HANDCombinedCrossAttention
    dec = model.decoder
    attns = [m for m in model.modules() if isinstance(m, HANDCombinedCrossAttention)]
    levels, key_pad, c, state = model.encode(image, hw, "line", 10 ** 9)
    K = n
    levels = [lv.expand(K, -1, -1) for lv in levels]
    key_pad = key_pad.expand(K, -1)
    st = {k: (v.expand(K, *v.shape[1:]) if torch.is_tensor(v) else v) for k, v in state.items()}
    for a in attns:
        a.kv_memo = {}
    dev = image.device
    last = torch.full((K, 1), dec.sot, dtype=torch.long, device=dev)
    scores = torch.zeros(K, device=dev); scores[1:] = float("-inf")
    seqs, cache, finished = [[] for _ in range(K)], [], []
    for t in range(cap):
        logp = torch.log_softmax(dec.step(last, cache, levels, key_pad, st).float(), -1)
        top = torch.topk((scores[:, None] + logp).view(-1), 2 * K)
        ns, nsc, org, tok = [], [], [], []
        for sc, idx in zip(top.values.tolist(), top.indices.tolist()):
            b, tk = divmod(idx, logp.shape[1])
            if sc == float("-inf"):
                continue
            if tk == dec.eot:
                finished.append((sc / (((5 + len(seqs[b]) + 1) / 6) ** alpha), seqs[b]))
                continue
            ns.append(seqs[b] + [tk]); nsc.append(sc); org.append(b); tok.append(tk)
            if len(ns) == K:
                break
        if not ns or len(finished) >= 3 * K:
            break
        while len(ns) < K:
            ns.append(ns[0]); nsc.append(float("-inf")); org.append(org[0]); tok.append(tok[0])
        o = torch.tensor(org, device=dev)
        cache[:] = [h.index_select(0, o) for h in cache]
        seqs, scores = ns, torch.tensor(nsc, device=dev)
        last = torch.tensor(tok, device=dev)[:, None]
    for a in attns:
        a.kv_memo = None
    out, seen = [], set()
    for _, s in sorted(finished, key=lambda f: -f[0]):
        if tuple(s) not in seen:
            seen.add(tuple(s)); out.append(s)
        if len(out) == n:
            break
    return out


def cmd_cands(a):
    from hand_paper_v1.datasets.read2016 import READ2016Level, load_charset, set_canvas
    from hand_paper_v1.models.hand import HANDModel
    from hand_paper_v1.postprocess.mt5 import hand_loglik, mt5_scores
    dev = torch.device("cuda")
    cs = load_charset(); idx = {c: i for i, c in enumerate(cs)}
    rows = json.load(open(os.path.join(CK, "pairs_oofc.json")))["rows"]
    _, dv, _ = split_rows(rows)
    pcodec, proposer = _load(os.path.join(CK, a.proposer, "best"), dev)
    scodec, scorer = (pcodec, proposer) if a.scorer == a.proposer else _load(os.path.join(CK, a.scorer, "best"), dev)
    proposer.eval(); scorer.eval()
    out = []
    for rf in ("A", "B"):                                   # recognizer fold; it transcribed the other fold's lines
        ck = torch.load(os.path.join(ROOT, OOF_CKPT[rf]), map_location="cpu", weights_only=False)
        set_canvas(ck["config"])
        hand = HANDModel(ck["config"], len(cs)).to(dev); hand.load_state_dict(ck["model"]); hand.eval()
        tf = "B" if rf == "A" else "A"
        ds = READ2016Level("line", f"oof_{tf}", ck["config"], cs)
        pos = {it["name"]: i for i, it in enumerate(ds.items)}
        for r in [r for r in dv if r["recogniser_fold"] == rf]:
            item = ds[pos[r["sample_id"]]]
            img = item["image"]
            from hand_paper_v1.datasets.read2016 import pad_images
            x, hw = pad_images([img], "line")
            ocr = ["".join(cs[t] for t in s) for s in ocr_nbest(hand, x.to(dev), hw, a.k)]
            enc = torch.tensor([pcodec.encode(r["src"], 128)], device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                g = proposer.generate(input_ids=enc, attention_mask=torch.ones_like(enc), max_new_tokens=60,
                                      num_beams=a.k, num_return_sequences=a.k, do_sample=False)
            mt = [pcodec.decode(x_.tolist()) for x_ in g]
            cands = list(dict.fromkeys([r["src"]] + ocr + mt))
            hl = hand_loglik(hand, img, tuple(img.shape[1:]), cands, idx, dev)
            cands = [c for c in cands if c in hl]
            ms = mt5_scores(scorer, scodec, r["src"], cands, 128)
            out.append({"sample_id": r["sample_id"], "scan": r["scan"], "src": r["src"], "tgt": r["tgt"], "cands": cands,
                        "origin": ["copy" if c == r["src"] else ("ocr" if c in ocr else "") + ("+mt5" if c in mt else "")
                                   for c in cands],
                        "ocr_ll": [hl[c] for c in cands], "mt5_ll": ms})
            if len(out) % 100 == 0:
                print("cands", len(out), flush=True)
        del hand; torch.cuda.empty_cache()
    os.makedirs(os.path.join(CK, "tune"), exist_ok=True)
    json.dump({"proposer": a.proposer, "scorer": a.scorer, "k": a.k, "rows": out},
              open(os.path.join(CK, "tune", f"cands_{a.tag}.json"), "w"), ensure_ascii=False)
    print("written", len(out))


def _pick(rows, lam, length_bonus=0.0):
    return [r["cands"][int(np.argmax([lam * h + (1 - lam) * m + length_bonus * len(c)
                                      for c, h, m in zip(r["cands"], r["ocr_ll"], r["mt5_ll"])]))] for r in rows]


def cmd_select(a):
    import Levenshtein
    from hand_paper_v1.metrics.text import text_metrics
    d = json.load(open(os.path.join(CK, "tune", f"cands_{a.tag}.json")))
    rows = d["rows"]
    src, ref = [r["src"] for r in rows], [r["tgt"] for r in rows]
    scans = sorted({r["scan"] for r in rows})
    fold = np.array([scans.index(r["scan"]) % 2 for r in rows])
    grid = [round(x, 2) for x in np.linspace(0, 1, 21)]
    cer = lambda P, sel: text_metrics([p for p, s in zip(P, sel) if s], [g for g, s in zip(ref, sel) if s])["cer_dan"]
    final, folds = list(src), []
    for f in (0, 1):
        tune, test = fold != f, fold == f
        curve = {lam: cer(_pick(rows, lam), tune) for lam in grid}
        lam = min(curve, key=lambda k: (curve[k], -k))
        P = _pick(rows, lam)
        for i in np.where(test)[0]:
            final[i] = P[i]
        folds.append({"fold": f, "lambda": lam, "tune_cer": curve[lam], "test_cer_copy": cer(src, test),
                      "test_cer_rescored": cer(P, test), "test_cer_lambda1": cer(_pick(rows, 1.0), test)})
    full_curve = {lam: text_metrics(_pick(rows, lam), ref)["cer_dan"] for lam in grid}
    oracle = [min(r["cands"], key=lambda c: Levenshtein.distance(c, r["tgt"])) for r in rows]
    lam1 = _pick(rows, 1.0)
    res = {"tag": a.tag, "proposer": d["proposer"], "scorer": d["scorer"], "k": d["k"], "lines": len(rows),
           "candidates_mean": float(np.mean([len(r["cands"]) for r in rows])),
           "copy": correction_metrics(src, src, ref) | {"cer": text_metrics(src, ref)["cer_dan"]},
           "ocr_nbest_only_lambda1": correction_metrics(src, lam1, ref),
           "crossfit_rescored": correction_metrics(src, final, ref), "folds": folds,
           "oracle": text_metrics(oracle, ref), "lambda_curve_all_dev": full_curve,
           "lambda_selected_all_dev": min(full_curve, key=lambda k: (full_curve[k], -k))}
    os.makedirs(TUNE, exist_ok=True)
    json.dump(res, open(os.path.join(TUNE, f"select_{a.tag}.json"), "w"), indent=1)
    keys = ("output_cer", "output_wer", "improved", "worsened", "perfect_inputs_damaged", "correction_precision", "correction_recall")
    print("copy        ", round(res["copy"]["cer"] * 100, 3))
    print("λ=1 OCR-only", {k: round(res["ocr_nbest_only_lambda1"][k], 4) for k in keys})
    print("cross-fitted", {k: round(res["crossfit_rescored"][k], 4) for k in keys}, [(f["lambda"]) for f in folds])
    print("oracle      ", round(res["oracle"]["cer_dan"] * 100, 3), "cands/line", round(res["candidates_mean"], 1))
    print("λ curve (all dev)", {k: round(v * 100, 3) for k, v in full_curve.items()})


def _features(r):
    import Levenshtein
    F = []
    oll = np.array(r["ocr_ll"]); mll = np.array(r["mt5_ll"])
    orank = np.argsort(np.argsort(-oll)); mrank = np.argsort(np.argsort(-mll))
    for k, c in enumerate(r["cands"]):
        L = max(1, len(c))
        o = r["origin"][k]
        F.append([oll[k], oll[k] / L, oll[k] - oll.max(), mll[k], mll[k] / L, mll[k] - mll.max(), orank[k], mrank[k],
                  Levenshtein.distance(c, r["src"]), len(c) - len(r["src"]), float(o == "copy"), float("ocr" in o),
                  float("mt5" in o)])
    return np.array(F, dtype=np.float64)


def cmd_rerank(a):
    """Learned reranker over candidate features (logistic regression on 'candidate is the best in its pool'), 2-fold
    cross-fitted over mT5-dev scans; ties broken toward the OCR top-1."""
    import Levenshtein
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    d = json.load(open(os.path.join(CK, "tune", f"cands_{a.tag}.json")))
    rows = d["rows"]
    src, ref = [r["src"] for r in rows], [r["tgt"] for r in rows]
    scans = sorted({r["scan"] for r in rows})
    fold = np.array([scans.index(r["scan"]) % 2 for r in rows])
    feats = [_features(r) for r in rows]
    best = []
    for r in rows:
        dist = [Levenshtein.distance(c, r["tgt"]) for c in r["cands"]]
        m = min(dist)
        best.append(np.array([float(x == m and dist[0] > m) for x in dist]))   # label: strictly better than OCR top-1
    final = list(src)
    for f in (0, 1):
        tr = [i for i in range(len(rows)) if fold[i] != f]
        X = np.concatenate([feats[i] for i in tr]); y = np.concatenate([best[i] for i in tr])
        sc = StandardScaler().fit(X)
        clf = LogisticRegression(C=a.C, max_iter=2000, class_weight="balanced").fit(sc.transform(X), y)
        # threshold: chosen on the training half (maximise CER gain), applied to the other half
        def apply(idx, th):
            out = {}
            for i in idx:
                p = clf.predict_proba(sc.transform(feats[i]))[:, 1]
                k = int(np.argmax(p))
                out[i] = rows[i]["cands"][k] if p[k] >= th and k != 0 else src[i]
            return out
        ths = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99]
        def edits(o):
            return sum(Levenshtein.distance(o[i], ref[i]) for i in o)
        th = min(ths, key=lambda t: (edits(apply(tr, t)), -t))
        te = [i for i in range(len(rows)) if fold[i] == f]
        for i, o in apply(te, th).items():
            final[i] = o
        print("fold", f, "threshold", th, flush=True)
    res = {"tag": a.tag, "C": a.C, "crossfit_reranked": correction_metrics(src, final, ref),
           "copy_cer": correction_metrics(src, src, ref)["output_cer"]}
    os.makedirs(TUNE, exist_ok=True)
    json.dump(res, open(os.path.join(TUNE, f"rerank_{a.tag}_C{a.C}.json"), "w"), indent=1)
    keys = ("output_cer", "output_wer", "improved", "worsened", "perfect_inputs_damaged", "correction_precision", "correction_recall")
    print("reranked", {k: round(res["crossfit_reranked"][k], 4) for k in keys})


def cmd_listwise(a):
    """Conditional-logit reranker: per line, softmax over its candidates of w·f(c); target = uniform over the candidates
    closest to GT (edit distance); L2-regularised; argmax at inference (OCR top-1 is an ordinary candidate).
    2-fold cross-fitted over mT5-dev scans; regularisation chosen by an inner 2-fold split of the training half."""
    import Levenshtein
    rows = json.load(open(os.path.join(CK, "tune", f"cands_{a.tag}.json")))["rows"]
    src, ref = [r["src"] for r in rows], [r["tgt"] for r in rows]
    scans = sorted({r["scan"] for r in rows})
    sidx = np.array([scans.index(r["scan"]) for r in rows])
    feats = [_features(r) for r in rows]
    dists = [np.array([Levenshtein.distance(c, r["tgt"]) for c in r["cands"]], dtype=float) for r in rows]

    def fit(idx, l2):
        X = np.concatenate([feats[i] for i in idx]); mu, sd = X.mean(0), X.std(0) + 1e-6
        Xs = [torch.tensor((feats[i] - mu) / sd, dtype=torch.float32) for i in idx]
        T = []
        for i in idx:
            t = (dists[i] == dists[i].min()).astype(np.float32); T.append(torch.tensor(t / t.sum()))
        D = [torch.tensor(dists[i] - dists[i][0], dtype=torch.float32) for i in idx]   # edits relative to OCR top-1
        w = torch.zeros(X.shape[1], requires_grad=True)
        opt = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad()
            if a.objective == "risk":                               # expected edit distance (minimum-risk training)
                loss = sum((torch.softmax(x @ w, 0) * dd).sum() for x, dd in zip(Xs, D)) / len(Xs) + l2 * (w ** 2).sum()
            else:
                loss = sum(-(t * torch.log_softmax(x @ w, 0)).sum() for x, t in zip(Xs, T)) / len(Xs) + l2 * (w ** 2).sum()
            loss.backward(); return loss
        opt.step(closure)
        return w.detach().numpy(), mu, sd

    def choose(idx, model):
        w, mu, sd = model
        return {i: rows[i]["cands"][int(np.argmax(((feats[i] - mu) / sd) @ w))] for i in idx}

    def edits(o):
        return sum(Levenshtein.distance(o[i], ref[i]) for i in o)

    final, folds = list(src), []
    for f in (0, 1):
        tr = [i for i in range(len(rows)) if sidx[i] % 2 != f]
        te = [i for i in range(len(rows)) if sidx[i] % 2 == f]
        inner = {}
        for l2 in (1e-3, 1e-2, 1e-1, 1.0):                       # inner 2-fold over the training half's scans
            e = 0
            for g in (0, 1):
                a_ = [i for i in tr if (sidx[i] // 2) % 2 != g]; b_ = [i for i in tr if (sidx[i] // 2) % 2 == g]
                e += edits(choose(b_, fit(a_, l2)))
            inner[l2] = e
        l2 = min(inner, key=lambda k: (inner[k], -k))
        model = fit(tr, l2)
        for i, o in choose(te, model).items():
            final[i] = o
        folds.append({"fold": f, "l2": l2, "inner_edits": inner, "weights": dict(zip(
            ["ocr_ll", "ocr_ll_norm", "ocr_ll_gap", "mt5_ll", "mt5_ll_norm", "mt5_ll_gap", "ocr_rank", "mt5_rank",
             "dist_to_ocr", "len_diff", "is_copy", "from_ocr", "from_mt5"], [round(float(x), 3) for x in model[0]]))})
    res = {"tag": a.tag, "objective": a.objective, "method": "listwise reranker, 2-fold cross-fitted over mT5-dev scans",
           "crossfit_reranked": correction_metrics(src, final, ref), "folds": folds}
    os.makedirs(TUNE, exist_ok=True)
    json.dump(res, open(os.path.join(TUNE, f"listwise_{a.tag}_{a.objective}.json"), "w"), indent=1)
    keys = ("output_cer", "output_wer", "improved", "worsened", "perfect_inputs_damaged", "correction_precision", "correction_recall")
    print("listwise", {k: round(res["crossfit_reranked"][k], 4) for k in keys}, [fd["l2"] for fd in folds])
    print(folds[0]["weights"])


def cmd_nbest(a):
    """N-best inputs: for every OOF pair (train and dev), the out-of-fold recognizer's beam alternatives (OCR top-1 first,
    then up to k-1 distinct beam hypotheses). -> outputs/mt5_recovery/nbest_oofc.json"""
    from hand_paper_v1.datasets.read2016 import READ2016Level, load_charset, pad_images, set_canvas
    from hand_paper_v1.models.hand import HANDModel
    dev = torch.device("cuda")
    cs = load_charset()
    rows = json.load(open(os.path.join(CK, "pairs_oofc.json")))["rows"]
    out = {}
    for rf in ("A", "B"):
        ck = torch.load(os.path.join(ROOT, OOF_CKPT[rf]), map_location="cpu", weights_only=False)
        set_canvas(ck["config"])
        hand = HANDModel(ck["config"], len(cs)).to(dev); hand.load_state_dict(ck["model"]); hand.eval()
        tf = "B" if rf == "A" else "A"
        ds = READ2016Level("line", f"oof_{tf}", ck["config"], cs)
        pos = {it["name"]: i for i, it in enumerate(ds.items)}
        for r in [r for r in rows if r["recogniser_fold"] == rf]:
            x, hw = pad_images([ds[pos[r["sample_id"]]]["image"]], "line")
            alts = ["".join(cs[t] for t in s_) for s_ in ocr_nbest(hand, x.to(dev), hw, a.k)]
            out[r["sample_id"]] = list(dict.fromkeys([r["src"]] + alts))[:a.k]
            if len(out) % 500 == 0:
                print("nbest", len(out), flush=True)
        del hand; torch.cuda.empty_cache()
    json.dump({"k": a.k, "nbest": out}, open(os.path.join(CK, "nbest_oofc.json"), "w"), ensure_ascii=False)
    print("written", len(out))


def cmd_gate(a):
    """Image-gated correction: accept an mT5 edit only when the out-of-fold recognizer supports it on the image:
    log p_OCR(out | image) − log p_OCR(top-1 | image) ≥ −δ. δ chosen by 2-fold cross-fitting over mT5-dev scans."""
    import Levenshtein
    from hand_paper_v1.datasets.read2016 import READ2016Level, load_charset, set_canvas
    from hand_paper_v1.models.hand import HANDModel
    from hand_paper_v1.postprocess.mt5 import hand_loglik
    dev = torch.device("cuda")
    cs = load_charset(); idx = {c: i for i, c in enumerate(cs)}
    o = json.load(open(os.path.join(CK, a.run, "dev_outputs_b1.json")))
    rows = json.load(open(os.path.join(CK, "pairs_oofc.json")))["rows"]
    _, dv, _ = split_rows(rows)
    assert [r["tgt"] for r in dv] == o["ref"]
    cache = os.path.join(CK, "tune", f"gate_scores_{a.run}.json")
    if os.path.exists(cache):
        sc = json.load(open(cache))
    else:
        sc = {}
        for rf in ("A", "B"):
            ck = torch.load(os.path.join(ROOT, OOF_CKPT[rf]), map_location="cpu", weights_only=False)
            set_canvas(ck["config"])
            hand = HANDModel(ck["config"], len(cs)).to(dev); hand.load_state_dict(ck["model"]); hand.eval()
            ds = READ2016Level("line", f"oof_{'B' if rf == 'A' else 'A'}", ck["config"], cs)
            pos = {it["name"]: i for i, it in enumerate(ds.items)}
            for k, r in enumerate(dv):
                if r["recogniser_fold"] != rf or o["out"][k] == r["src"]:
                    continue
                img = ds[pos[r["sample_id"]]]["image"]
                hl = hand_loglik(hand, img, tuple(img.shape[1:]), [r["src"], o["out"][k]], idx, dev)
                sc[str(k)] = [hl.get(r["src"]), hl.get(o["out"][k])]
            del hand; torch.cuda.empty_cache()
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        json.dump(sc, open(cache, "w"))
    src, out, ref = o["src"], o["out"], o["ref"]
    margin = {int(k): (v[1] - v[0]) if v[1] is not None and v[0] is not None else -1e9 for k, v in sc.items()}

    def gated(delta, sel):
        return [out[i] if (i in margin and margin[i] >= -delta and sel[i]) else src[i] for i in range(len(src))]
    scans = sorted({r["scan"] for r in dv})
    fold = np.array([scans.index(r["scan"]) % 2 for r in dv])
    grid = [0.0, 0.5, 1, 2, 3, 4, 6, 8, 12, 16, 1e9]
    final, folds = list(src), []
    edits = lambda P, sel: sum(Levenshtein.distance(P[i], ref[i]) for i in range(len(P)) if sel[i])
    for f in (0, 1):
        tune, test = fold != f, fold == f
        curve = {d: edits(gated(d, tune), tune) for d in grid}
        d = min(curve, key=lambda k: (curve[k], k))
        P = gated(d, test)
        for i in np.where(test)[0]:
            final[i] = P[i]
        folds.append({"fold": f, "delta": d, "tune_edits": curve})
    allsel = np.ones(len(src), bool)
    res = {"run": a.run, "ungated": correction_metrics(src, out, ref), "gated_crossfit": correction_metrics(src, final, ref),
           "folds": folds, "delta_curve_all_dev": {str(d): correction_metrics(src, gated(d, allsel), ref)["output_cer"] for d in grid}}
    os.makedirs(TUNE, exist_ok=True)
    json.dump(res, open(os.path.join(TUNE, f"gate_{a.run}.json"), "w"), indent=1)
    keys = ("output_cer", "output_wer", "improved", "worsened", "perfect_inputs_damaged", "correction_precision", "correction_recall")
    print("ungated", {k: round(res["ungated"][k], 4) for k in keys})
    print("gated  ", {k: round(res["gated_crossfit"][k], 4) for k in keys}, [fd["delta"] for fd in folds])
    print("δ curve", {k: round(v * 100, 3) for k, v in res["delta_curve_all_dev"].items()})


def scan_bootstrap(src, out, ref, scans, B=10000, seed=0):
    """Paired bootstrap over source scans: 95 % CI of (CER_out − CER_src) and (WER_out − WER_src) in percentage points."""
    import Levenshtein
    us = sorted(set(scans)); sidx = np.array([us.index(x) for x in scans])
    ea = np.array([Levenshtein.distance(a_, g) for a_, g in zip(src, ref)])
    eb = np.array([Levenshtein.distance(b_, g) for b_, g in zip(out, ref)])
    n = np.array([len(g) for g in ref])
    wa = np.array([Levenshtein.distance(a_.split(), g.split()) for a_, g in zip(src, ref)])
    wb = np.array([Levenshtein.distance(b_.split(), g.split()) for b_, g in zip(out, ref)])
    nw = np.array([len(g.split()) for g in ref])
    P = {k: np.bincount(sidx, w, len(us)) for k, w in (("ea", ea), ("eb", eb), ("n", n), ("wa", wa), ("wb", wb), ("nw", nw))}
    dr = np.random.default_rng(seed).integers(0, len(us), (B, len(us)))
    dc = (P["eb"][dr].sum(1) - P["ea"][dr].sum(1)) / P["n"][dr].sum(1) * 100
    dw = (P["wb"][dr].sum(1) - P["wa"][dr].sum(1)) / P["nw"][dr].sum(1) * 100
    return [float(np.percentile(dc, 2.5)), float(np.percentile(dc, 97.5))], [float(np.percentile(dw, 2.5)), float(np.percentile(dw, 97.5))]


def _combine_inputs(a):
    C = json.load(open(os.path.join(CK, "tune", f"cands_{a.cands}.json")))["rows"]
    o = json.load(open(os.path.join(CK, a.run, "dev_outputs_b1.json")))
    G = json.load(open(os.path.join(CK, "tune", f"gate_scores_{a.run}.json")))
    assert [r["tgt"] for r in C] == o["ref"] and [r["src"] for r in C] == o["src"]
    base, base_ll = [], []
    for r in C:                                            # OCR N-best rescoring: max log p_OCR over copy + OCR 8-best
        ks = [k for k, og in enumerate(r["origin"]) if og == "copy" or "ocr" in og]
        k = max(ks, key=lambda k: r["ocr_ll"][k]); base.append(r["cands"][k]); base_ll.append(r["ocr_ll"][k])
    return C, o, G, base, base_ll


def combine_outputs(o, G, base, base_ll, delta, sel=None):
    """OCR N-best choice, replaced by the mT5 edit iff log p_OCR(edit | image) >= log p_OCR(N-best choice | image) − δ."""
    out = list(o["src"])
    for i in range(len(out)):
        if sel is not None and not sel[i]:
            continue
        out[i] = base[i]; g = G.get(str(i))
        if o["out"][i] != o["src"][i] and g and g[1] is not None and g[1] >= base_ll[i] - delta:
            out[i] = o["out"][i]
    return out


GATE_GRID = [0, 0.5, 1, 2, 3, 4, 6, 8, 1e9]


def cmd_combine(a):
    import Levenshtein
    C, o, G, base, base_ll = _combine_inputs(a)
    src, ref = o["src"], o["ref"]
    scans = [r["scan"] for r in C]
    us = sorted(set(scans)); fold = np.array([us.index(x) % 2 for x in scans])
    ed = lambda P, sel: sum(Levenshtein.distance(P[i], ref[i]) for i in range(len(P)) if sel[i])
    final, ds = list(src), []
    for f in (0, 1):
        tune, test = fold != f, fold == f
        d = min(GATE_GRID, key=lambda d: (ed(combine_outputs(o, G, base, base_ll, d, tune), tune), d)); ds.append(d)
        P = combine_outputs(o, G, base, base_ll, d, test)
        for i in np.where(test)[0]:
            final[i] = P[i]
    ci_c, ci_w = scan_bootstrap(src, final, ref, scans)
    res = {"run": a.run, "cands": a.cands, "deltas": ds, **correction_metrics(src, final, ref),
           "delta_cer_ci95_pp": ci_c, "delta_wer_ci95_pp": ci_w}
    os.makedirs(TUNE, exist_ok=True)
    json.dump(res, open(os.path.join(TUNE, f"combine_{a.run}.json"), "w"), indent=1)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items() if k in
           ("output_cer", "output_wer", "improved", "worsened", "perfect_inputs_damaged", "deltas", "delta_cer_ci95_pp")})


SAFE_GRID = [-8, -4, -2, -1, 0, 0.5, 1, 2, 4, 8, 1e9, -1e9]          # -1e9: no mT5 edits (OCR N-best rescoring alone)


def cmd_safe(a):
    """δ sweep (descriptive) and cross-fitted damage-constrained selection."""
    import Levenshtein
    C, o, G, base, base_ll = _combine_inputs(a)
    src, ref = o["src"], o["ref"]
    scans = [r["scan"] for r in C]
    us = sorted(set(scans)); fold = np.array([us.index(x) % 2 for x in scans])
    perfect = np.array([s_ == g for s_, g in zip(src, ref)])
    allsel = np.ones(len(src), bool)

    def row(P):
        m = correction_metrics(src, P, ref)
        ci_c, ci_w = scan_bootstrap(src, P, ref, scans)
        acc = sum(p != s_ for p, s_ in zip(P, src))
        return {"cer": m["output_cer"] * 100, "wer": m["output_wer"] * 100,
                "d_cer_pp": (m["output_cer"] - m["input_cer"]) * 100, "d_wer_pp": (m["output_wer"] - m["input_wer"]) * 100,
                "d_cer_ci95": ci_c, "d_wer_ci95": ci_w, "improved": m["improved"], "worsened": m["worsened"],
                "useful_chars": m["edits_useful"], "harmful_chars": m["edits_harmful"],
                "precision": m["correction_precision"], "recall": m["correction_recall"],
                "perfect_lines": m["perfect_inputs"], "perfect_damaged": m["perfect_inputs_damaged"],
                "perfect_damage_pct": 100 * m["perfect_inputs_damaged"] / max(1, m["perfect_inputs"]),
                "accepted_edits": acc, "abstention_copy_rate": 1 - acc / len(src)}
    sweep = {str(d): row(combine_outputs(o, G, base, base_ll, d)) for d in SAFE_GRID}
    ed = lambda P, sel: sum(Levenshtein.distance(P[i], ref[i]) for i in range(len(P)) if sel[i])
    dmg = lambda P, sel: 100 * sum(P[i] != src[i] for i in range(len(P)) if sel[i] and perfect[i]) / max(1, int((sel & perfect).sum()))
    final, chosen = list(src), []
    for f in (0, 1):
        tune, test = fold != f, fold == f
        ok = [d for d in SAFE_GRID if dmg(combine_outputs(o, G, base, base_ll, d, tune), tune) <= 1.0]
        d = min(ok, key=lambda d: (ed(combine_outputs(o, G, base, base_ll, d, tune), tune), -d)) if ok else -1e9
        chosen.append({"fold": f, "eligible": ok, "delta": d})
        P = combine_outputs(o, G, base, base_ll, d, test)
        for i in np.where(test)[0]:
            final[i] = P[i]
    sel_row = row(final)
    success = (sel_row["perfect_damage_pct"] <= 1.0 and sel_row["d_cer_pp"] < 0 and sel_row["d_cer_ci95"][1] < 0)
    res = {"run": a.run, "cands": a.cands, "sweep": sweep, "crossfit_safe": {"folds": chosen, **sel_row},
           "success": success, "wer_le_copy": sel_row["d_wer_pp"] <= 0,
           "verdict": "SAFETY-CONSTRAINED IMPROVEMENT ESTABLISHED" if success else "SAFETY-CONSTRAINED IMPROVEMENT NOT ESTABLISHED"}
    os.makedirs(TUNE, exist_ok=True)
    json.dump(res, open(os.path.join(TUNE, f"safe_{a.run}.json"), "w"), indent=1)
    for d, r in sweep.items():
        print(f"δ={d:>14s} CER {r['cer']:.3f} WER {r['wer']:.3f} dCER {r['d_cer_pp']:+.3f} CI [{r['d_cer_ci95'][0]:+.3f},{r['d_cer_ci95'][1]:+.3f}] "
              f"dWER {r['d_wer_pp']:+.3f} impr/wors {r['improved']}/{r['worsened']} useful/harm {r['useful_chars']}/{r['harmful_chars']} "
              f"prec {r['precision']:.3f} rec {r['recall']:.4f} dmg {r['perfect_damaged']}/{r['perfect_lines']} ({r['perfect_damage_pct']:.2f} %) acc {r['accepted_edits']}")
    print("crossfit", chosen, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in sel_row.items()})
    print(res["verdict"], "WER<=copy:", res["wer_le_copy"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cands", "select", "rerank", "listwise", "nbest", "gate", "combine", "safe"])
    ap.add_argument("--cands", default="T1_D1")
    ap.add_argument("--run", default=None)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--objective", default="logit", choices=["logit", "risk"])
    ap.add_argument("--proposer", default="D1_s0")
    ap.add_argument("--scorer", default="D1_s0")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    {"cands": cmd_cands, "select": cmd_select, "rerank": cmd_rerank, "listwise": cmd_listwise, "nbest": cmd_nbest, "gate": cmd_gate, "combine": cmd_combine, "safe": cmd_safe}[a.cmd](a)


if __name__ == "__main__":
    main()
