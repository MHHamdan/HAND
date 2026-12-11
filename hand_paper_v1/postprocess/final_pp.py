"""Post-processing on the FINAL systems (VALIDATION ONLY).

Ensemble N-best beam search (mean log-softmax over the K frozen line models per step) + rescoring with in-domain
Kneser-Ney character / word LMs (TRAIN lines only) and a ByT5-small line LM (TRAIN lines only). Weights are fitted by
grouped 5-fold cross-validation on the validation N-best lists (the frozen ensembles saw every training line, so no
out-of-fold training N-best exists); reported numbers are out-of-fold. Frozen evaluators are not edited: for the
paragraph / page runs the rescoring decoder replaces their module attribute `ensemble_decode` at run time.

    python -m hand_paper_v1.postprocess.final_pp nbest --corpus READ
    python -m hand_paper_v1.postprocess.final_pp byt5_train --corpus READ
    python -m hand_paper_v1.postprocess.final_pp byt5_score --corpus READ
    python -m hand_paper_v1.postprocess.final_pp select --corpus READ
    python -m hand_paper_v1.postprocess.final_pp pipeline --corpus READ --target paragraph
"""
import argparse
import itertools
import json
import os
import random
import sys
import time
from collections import Counter

import editdistance
import numpy as np
import torch

from hand.basic.metric_manager import format_string_for_cer, format_string_for_wer
from hand_paper_v1.metrics.text import strip_layout, text_metrics
from hand_paper_v1.training.provenance import ROOT

FREEZE = {"READ": "FINAL_SUBMISSION_FREEZE.json", "RIMES": "FINAL_SUBMISSION_FREEZE_RIMES.json",
          "IAM": "FINAL_SUBMISSION_FREEZE_IAM.json", "KHATT": "FINAL_SUBMISSION_FREEZE_KHATT.json"}
FROZEN_LINE_VAL = {"READ": 3.28, "RIMES": 1.847, "IAM": 3.63, "KHATT": 4.205}
CACHE = os.path.join(ROOT, "outputs", "final_pp")                       # git-ignored: N-best text, ByT5 weights
RES = os.path.join(ROOT, "experiments", "mt5_recovery", "final_pp")     # summaries only (no text)
NB = 16
EPS = 1e-9


def freeze(corpus):
    return json.load(open(os.path.join(ROOT, "experiments", "arxiv_v1_reconstruction", FREEZE[corpus])))


def load_models(corpus, dev):
    from hand_paper_v1.datasets.read2016 import load_charset, set_canvas
    from hand_paper_v1.models.hand import HANDModel
    models, cfg0, cs = [], None, None
    for r in freeze(corpus)["recognizer_ensemble"]:
        ck = torch.load(os.path.join(ROOT, r["path"]), map_location="cpu", weights_only=False)
        cfg0 = cfg0 or ck["config"]
        cs = cs or load_charset(cfg0)
        m = HANDModel(ck["config"], len(cs)).to(dev)
        m.load_state_dict(ck["model"])
        m.eval()
        assert not getattr(m.decoder, "use_doc_pe", False)
        models.append(m)
    set_canvas(cfg0)
    return models, cfg0, cs


# ---------------------------------------------------------------- ensemble beam search

@torch.no_grad()
def ensemble_beam(models, images_per_model, image_hw, level, K=NB, cap=400):
    """Beam search over the frozen ensemble. Per step: mean over models of log-softmax. Returns, per sample, a list of
    (ids, raw_logp, norm_score, capped) sorted by norm_score = raw / (len + 1), best first; K = 1 is greedy."""
    from hand_paper_v1.analysis.line_ensemble import line_caps
    from hand_paper_v1.models.hierarchical_fusion import HANDCombinedCrossAttention
    B = images_per_model[0].shape[0]
    caps = line_caps(models, image_hw, cap) if level == "line" else [cap] * B
    rep = lambda t: t.repeat_interleave(K, 0)
    encs, attns = [], []
    for m, x in zip(models, images_per_model):
        lv, kp, c, st = m.encode(x, image_hw, level, 10 ** 9)
        lv = [rep(z) for z in lv]
        kp = rep(kp)
        st = {k: (rep(v) if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == B else v) for k, v in st.items()}
        for a in m._sparse_modules():
            if torch.is_tensor(getattr(a, "canvas_w", None)) and a.canvas_w.shape[0] == B:
                a.canvas_w = rep(a.canvas_w)
        encs.append((lv, kp, c, st))
        a = [z for z in m.modules() if isinstance(z, HANDCombinedCrossAttention)]
        for z in a:
            z.kv_memo = {}
        attns.append(a)
    dec0 = models[0].decoder
    dev = images_per_model[0].device
    R, M = B * K, len(models)
    last = torch.full((R, 1), dec0.sot, dtype=torch.long, device=dev)
    caches = [[] for _ in models]
    scores = torch.full((B, K), float("-inf"), device=dev)
    scores[:, 0] = 0
    seqs = [[[] for _ in range(K)] for _ in range(B)]
    fin = [[] for _ in range(B)]
    done = [False] * B
    hit = [False] * B
    for step in range(max(caps) + 1):
        sc_cpu = scores.tolist()
        for b in range(B):
            if not done[b] and step >= caps[b]:
                for k in range(K):
                    if sc_cpu[b][k] != float("-inf"):
                        fin[b].append((sc_cpu[b][k], seqs[b][k], True))
                done[b] = hit[b] = True
        if all(done):
            break
        lp = 0
        for m, (lv, kp, c, st), cache in zip(models, encs, caches):
            lp = lp + torch.log_softmax(m.decoder.step(last, cache, lv, kp, st).float(), -1)
        lp = lp / M
        V = lp.shape[-1]
        cand = (scores.view(R, 1) + lp).view(B, K * V)
        tv, ti = torch.topk(cand, 2 * K, dim=-1)
        tv, ti = tv.tolist(), ti.tolist()
        org, tok, nsc, nseq = [], [], [], []
        for b in range(B):
            live = []
            if not done[b]:
                for r, (sc, idx) in enumerate(zip(tv[b], ti[b])):
                    if sc == float("-inf"):
                        break
                    k, t = divmod(idx, V)
                    if t == dec0.eot:
                        if r < K:
                            fin[b].append((sc, seqs[b][k], False))
                        continue
                    live.append((sc, k, t))
                    if len(live) == K:
                        break
                if len(fin[b]) >= K:
                    done[b] = True
            if done[b] or not live:
                done[b] = True
                live = [(float("-inf"), 0, dec0.eot)] * K
            while len(live) < K:
                live.append((float("-inf"), live[0][1], live[0][2]))
            for sc, k, t in live:
                org.append(b * K + k); tok.append(t); nsc.append(sc); nseq.append(seqs[b][k] + [t])
        if all(done):
            break
        o = torch.tensor(org, device=dev)
        for cache in caches:
            cache[:] = [h.index_select(0, o) for h in cache]
        scores = torch.tensor(nsc, device=dev).view(B, K)
        seqs = [nseq[b * K:(b + 1) * K] for b in range(B)]
        last = torch.tensor(tok, device=dev)[:, None]
    for a in attns:
        for z in a:
            z.kv_memo = None
    out = []
    for b in range(B):
        h = sorted(((ids, raw, raw / (len(ids) + 1), cp) for raw, ids, cp in fin[b]), key=lambda z: -z[2])[:K]
        out.append(h)
    ensemble_beam.hit_cap = hit
    return out


# ---------------------------------------------------------------- data

def line_items(corpus, cfg, cs, split):
    from hand_paper_v1.datasets.read2016 import READ2016Level
    ds = READ2016Level("line", split, cfg, cs)
    return ds


def group_of(it):
    if "scan_path" in it:
        return os.path.basename(it["scan_path"])
    return it.get("writer") or it.get("document") or it["name"]


def train_texts(corpus):
    ck = torch.load(os.path.join(ROOT, freeze(corpus)["recognizer_ensemble"][0]["path"]), map_location="cpu",
                    weights_only=False)
    from hand_paper_v1.datasets.read2016 import READ2016Level, load_charset
    ds = READ2016Level("line", "train", ck["config"], load_charset(ck["config"]))
    return [it["text"] for it in ds.items], [group_of(it) for it in ds.items]


def cmd_nbest(a):
    from hand_paper_v1.analysis.line_ensemble import ensemble_decode
    from hand_paper_v1.datasets.read2016 import collate
    dev = torch.device("cuda")
    models, cfg, cs = load_models(a.corpus, dev)
    ds = line_items(a.corpus, cfg, cs, "valid")
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=False, num_workers=6,
                                     collate_fn=lambda b: collate(b, len(cs)))
    rows, mism, t0 = [], 0, time.time()
    dec = lambda ids: "".join(cs[t] for t in ids)
    for b in dl:
        x = b["images"].to(dev)
        xs = [x] * len(models)
        g0 = ensemble_decode(models, xs, b["image_hw"], "line")
        g1 = ensemble_beam(models, xs, b["image_hw"], "line", K=1)
        hc1 = list(ensemble_beam.hit_cap)
        nb = ensemble_beam(models, xs, b["image_hw"], "line", K=NB)
        for i, name in enumerate(b["names"]):
            it = ds.items[len(rows)]
            assert it["name"] == name
            gi, graw, _, gcap = g1[i][0]
            mism += list(gi) != list(g0[i])
            greedy = dec(g0[i])
            cands, ll, ln = [greedy], [graw], [len(gi)]
            for ids, raw, _, cp in nb[i]:
                s = dec(ids)
                if s not in cands:
                    cands.append(s); ll.append(raw); ln.append(len(ids))
            rows.append({"name": name, "group": group_of(it), "ref": b["texts"][i], "greedy": greedy,
                         "greedy_capped": hc1[i], "cands": cands, "ll": ll, "len": ln,
                         "beam_top1": dec(nb[i][0][0]) if nb[i] else greedy})
        print(f"nbest {len(rows)}/{len(ds)} mismatches {mism} {time.time() - t0:.0f}s", flush=True)
    met = text_metrics([r["greedy"] for r in rows], [r["ref"] for r in rows])
    os.makedirs(CACHE, exist_ok=True)
    json.dump({"corpus": a.corpus, "k": NB, "greedy_mismatches_vs_frozen": mism, "rows": rows},
              open(os.path.join(CACHE, f"nbest_{a.corpus}.json"), "w"), ensure_ascii=False)
    summ = {"corpus": a.corpus, "lines": len(rows), "beam1_vs_frozen_greedy_mismatches": mism,
            "greedy_cer": met["cer_dan"] * 100, "greedy_wer": met["wer_dan"] * 100,
            "frozen_line_val_cer": FROZEN_LINE_VAL[a.corpus],
            "beam16_top1_cer": text_metrics([r["beam_top1"] for r in rows], [r["ref"] for r in rows])["cer_dan"] * 100,
            "cands_mean": float(np.mean([len(r["cands"]) for r in rows])), "seconds": time.time() - t0}
    os.makedirs(RES, exist_ok=True)
    json.dump(summ, open(os.path.join(RES, f"nbest_{a.corpus}.json"), "w"), indent=1)
    print(summ)
    if mism or abs(summ["greedy_cer"] - FROZEN_LINE_VAL[a.corpus]) > 0.006:
        raise SystemExit(f"STOP: beam-1 / greedy verification failed for {a.corpus}")


# ---------------------------------------------------------------- ByT5 line LM

def byt5_ids(s):
    return [c + 3 for c in s.encode("utf-8")] + [1]


def byt5_batch(texts, dev, max_len=600):
    L = [byt5_ids(t)[:max_len] for t in texts]
    T = max(len(l) for l in L)
    lab = torch.full((len(L), T), -100, dtype=torch.long)
    for i, l in enumerate(L):
        lab[i, :len(l)] = torch.tensor(l)
    inp = torch.ones(len(L), 1, dtype=torch.long)
    return inp.to(dev), lab.to(dev)


def byt5_nll(model, texts, dev):
    inp, lab = byt5_batch(texts, dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=inp, attention_mask=torch.ones_like(inp), labels=lab).logits.float()
    lp = torch.log_softmax(logits, -1)
    m = lab != -100
    g = lp.gather(-1, lab.clamp(min=0)[..., None])[..., 0] * m
    return g.sum(1), m.sum(1)


def cmd_byt5_train(a):
    from transformers import T5ForConditionalGeneration
    dev = torch.device("cuda")
    torch.manual_seed(0)
    texts, groups = train_texts(a.corpus)
    us = sorted(set(groups)); random.Random(0).shuffle(us)
    hold = set(us[:max(1, round(0.05 * len(us)))])
    tr = [t for t, g in zip(texts, groups) if g not in hold]
    ho = [t for t, g in zip(texts, groups) if g in hold]
    model = T5ForConditionalGeneration.from_pretrained("google/byt5-small").to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    out = os.path.join(CACHE, f"byt5_{a.corpus}")
    best, bad, log = float("inf"), 0, []
    rng = random.Random(0)

    def evaluate():
        model.eval(); s = n = 0
        with torch.no_grad():
            for k in range(0, len(ho), 64):
                ll, ln = byt5_nll(model, ho[k:k + 64], dev); s -= ll.sum().item(); n += ln.sum().item()
        model.train(); return s / n
    log.append({"epoch": 0, "holdout_nll_per_byte": evaluate()})
    print(log[-1], flush=True)
    for ep in range(1, a.epochs + 1):
        order = list(range(len(tr))); rng.shuffle(order)
        t0 = time.time()
        for k in range(0, len(order), 32):
            inp, lab = byt5_batch([tr[i] for i in order[k:k + 32]], dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=inp, attention_mask=torch.ones_like(inp), labels=lab).loss
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        v = evaluate()
        log.append({"epoch": ep, "holdout_nll_per_byte": v, "seconds": time.time() - t0})
        print(log[-1], flush=True)
        if v < best - 1e-4:
            best, bad = v, 0
            model.save_pretrained(out)
        else:
            bad += 1
            if bad >= 3:
                break
    os.makedirs(RES, exist_ok=True)
    json.dump({"corpus": a.corpus, "train_lines": len(tr), "holdout_lines": len(ho), "holdout_groups": len(hold),
               "log": log, "best_holdout_nll_per_byte": best}, open(os.path.join(RES, f"byt5_train_{a.corpus}.json"), "w"),
              indent=1)


def load_byt5(corpus, dev):
    from transformers import T5ForConditionalGeneration
    m = T5ForConditionalGeneration.from_pretrained(os.path.join(CACHE, f"byt5_{corpus}")).to(dev)
    m.eval()
    return m


@torch.no_grad()
def byt5_scores(model, texts, dev, bs=128):
    out = []
    for k in range(0, len(texts), bs):
        out += byt5_nll(model, texts[k:k + bs], dev)[0].tolist()
    return out


def cmd_byt5_score(a):
    dev = torch.device("cuda")
    d = json.load(open(os.path.join(CACHE, f"nbest_{a.corpus}.json")))
    model = load_byt5(a.corpus, dev)
    flat = [c for r in d["rows"] for c in r["cands"]]
    sc = byt5_scores(model, flat, dev)
    res, k = {}, 0
    for r in d["rows"]:
        res[r["name"]] = sc[k:k + len(r["cands"])]; k += len(r["cands"])
    json.dump(res, open(os.path.join(CACHE, f"byt5scores_{a.corpus}.json"), "w"))
    print("byt5 scored", len(flat))


# ---------------------------------------------------------------- features + selection

FEATS = ("ll", "char", "word", "oov", "len", "byt5", "greedy")
G2 = {"char": [0, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0], "word": [0, 0.1, 0.2, 0.3, 0.5, 0.8],
      "oov": [0, -1, -2, -3], "len": [0, 0.5, 1, 2, 3]}
GB = [0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
GT = [0, 0.5, 1, 2, 3, 5]
SYSTEMS = {"ens_only": (("len",), False), "lm": (("char", "word", "oov", "len"), False),
           "byt5_only": (("byt5", "len"), False), "lm_byt5": (("char", "word", "oov", "len", "byt5"), False),
           "lm_safe": (("char", "word", "oov", "len"), True), "lm_byt5_safe": (("char", "word", "oov", "len", "byt5"), True)}
CANDIDATES = ("lm", "lm_safe", "lm_byt5", "lm_byt5_safe")
SAFE_TUNE = 0.5           # % of perfect tuning lines damaged allowed in safe mode
FOLDS = 5


def build_lms(corpus):
    from hand_paper_v1.postprocess.lm_rescore import KNLM
    texts, _ = train_texts(corpus)
    return KNLM(texts, 7), KNLM([t.split() for t in texts], 2), Counter(w for t in texts for w in t.split()), len(texts)


def features(cands, ll, greedy, lms, byt5=None):
    clm, wlm, vocab, _ = lms
    f = []
    for k, c in enumerate(cands):
        ws = c.split()
        inv = [w for w in ws if w in vocab]
        f.append([ll[k], clm.logprob(c), wlm.logprob(inv) if inv else 0.0, len(ws) - len(inv), len(c),
                  byt5[k] if byt5 is not None else 0.0, float(c == greedy)])
    return np.array(f, dtype=np.float64)


def combos(system):
    keep, safe = SYSTEMS[system]
    grid = {k: G2[k] for k in ("char", "word", "oov", "len") if k in keep}
    if "byt5" in keep:
        grid["byt5"] = GB
    if safe:
        grid["greedy"] = GT
    W = []
    for v in itertools.product(*grid.values()):
        w = dict(zip(grid, v))
        W.append([1.0] + [w.get(k, 0.0) for k in FEATS[1:]])
    return np.array(W)


def fmt(s):
    return format_string_for_cer(strip_layout(s), None)


def choose_all(F, W):
    """F list of (C_i, f) arrays, W (M, f) -> choice index (N, M)."""
    N, Cm = len(F), max(len(f) for f in F)
    P = np.full((N, Cm, len(FEATS)), 0.0)
    mask = np.zeros((N, Cm), bool)
    for i, f in enumerate(F):
        P[i, :len(f)] = f; mask[i, :len(f)] = True
    Pt, Wt = torch.from_numpy(P), torch.from_numpy(W)
    out = np.zeros((N, len(W)), np.int16)
    for k in range(0, len(W), 1024):
        S = torch.einsum("ncf,mf->nmc", Pt, Wt[k:k + 1024])
        S[~torch.from_numpy(mask)[:, None, :].expand_as(S)] = float("-inf")
        out[:, k:k + 1024] = S.argmax(-1).numpy()
    return out


def bootstrap(groups, base, out, ref, B=10000, seed=0):
    us = sorted(set(groups)); gi = np.array([us.index(g) for g in groups])
    ea = np.array([editdistance.eval(fmt(x), fmt(g)) for x, g in zip(base, ref)])
    eb = np.array([editdistance.eval(fmt(x), fmt(g)) for x, g in zip(out, ref)])
    n = np.array([len(fmt(g)) for g in ref])
    wf = lambda s: format_string_for_wer(strip_layout(s), None)
    wa = np.array([editdistance.eval(wf(x), wf(g)) for x, g in zip(base, ref)])
    wb = np.array([editdistance.eval(wf(x), wf(g)) for x, g in zip(out, ref)])
    nw = np.array([len(wf(g)) for g in ref])
    P = {k: np.bincount(gi, w, len(us)) for k, w in (("ea", ea), ("eb", eb), ("n", n), ("wa", wa), ("wb", wb), ("nw", nw))}
    dr = np.random.default_rng(seed).integers(0, len(us), (B, len(us)))
    dc = (P["eb"][dr].sum(1) - P["ea"][dr].sum(1)) / P["n"][dr].sum(1) * 100
    dw = (P["wb"][dr].sum(1) - P["wa"][dr].sum(1)) / P["nw"][dr].sum(1) * 100
    pc = lambda d: [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    return pc(dc), pc(dw)


def pick(W, err, dmg, perfect, sel, safe):
    """Index of the weight vector minimising tuning errors (ties: smaller L1 of the non-fixed weights)."""
    e = err[sel].sum(0).astype(np.float64)
    if safe:
        npf = max(1, int(perfect[sel].sum()))
        e[100 * dmg[sel].sum(0) / npf > SAFE_TUNE + EPS] = np.inf
    l1 = np.abs(W[:, 1:]).sum(1)
    return int(np.lexsort((l1, e))[0])


def load_rows(corpus, lms=None):
    d = json.load(open(os.path.join(CACHE, f"nbest_{corpus}.json")))
    rows = d["rows"]
    bp = os.path.join(CACHE, f"byt5scores_{corpus}.json")
    by = json.load(open(bp)) if os.path.exists(bp) else None
    lms = lms or build_lms(corpus)
    F = [features(r["cands"], r["ll"], r["greedy"], lms, by[r["name"]] if by else None) for r in rows]
    return rows, F, by is not None


def cmd_select(a):
    rows, F, have_byt5 = load_rows(a.corpus)
    ref = [r["ref"] for r in rows]
    greedy = [r["greedy"] for r in rows]
    groups = [r["group"] for r in rows]
    us = sorted(set(groups)); random.Random(0).shuffle(us)
    gfold = {g: i % FOLDS for i, g in enumerate(us)}
    fold = np.array([gfold[g] for g in groups])
    E = [np.array([editdistance.eval(fmt(c), fmt(r["ref"])) for c in r["cands"]]) for r in rows]
    perfect = np.array([e[0] == 0 for e in E])
    copy = text_metrics(greedy, ref)
    oracle = [r["cands"][int(np.argmin(e))] for r, e in zip(rows, E)]
    res = {"corpus": a.corpus, "lines": len(rows), "groups": len(us), "folds": FOLDS, "perfect_greedy_lines": int(perfect.sum()),
           "cands_mean": float(np.mean([len(r["cands"]) for r in rows])),
           "copy": {"cer": copy["cer_dan"] * 100, "wer": copy["wer_dan"] * 100},
           "oracle_cer": text_metrics(oracle, ref)["cer_dan"] * 100, "byt5_available": have_byt5, "systems": {}}
    outs = {}
    for name in SYSTEMS:
        keep, safe = SYSTEMS[name]
        if "byt5" in keep and not have_byt5:
            continue
        W = combos(name)
        ch = choose_all(F, W)
        err = np.stack([E[i][ch[i]] for i in range(len(rows))])               # (N, M)
        dmg = (err > 0) & perfect[:, None]
        final, fw = list(greedy), []
        for f in range(FOLDS):
            j = pick(W, err, dmg, perfect, fold != f, safe)
            fw.append({FEATS[q]: float(W[j, q]) for q in range(1, len(FEATS)) if W[j, q] or FEATS[q] in keep})
            for i in np.where(fold == f)[0]:
                final[i] = rows[i]["cands"][ch[i, j]]
        jf = pick(W, err, dmg, perfect, np.ones(len(rows), bool), safe)
        m = text_metrics(final, ref)
        ef = np.array([editdistance.eval(fmt(o), fmt(g)) for o, g in zip(final, ref)])
        e0 = np.array([e[0] for e in E])
        ci_c, ci_w = bootstrap(groups, greedy, final, ref)
        nd = int(((ef > 0) & perfect).sum())
        res["systems"][name] = {"cer": m["cer_dan"] * 100, "wer": m["wer_dan"] * 100,
                                "d_cer_pp": (m["cer_dan"] - copy["cer_dan"]) * 100, "d_cer_ci95_pp": ci_c,
                                "d_wer_pp": (m["wer_dan"] - copy["wer_dan"]) * 100, "d_wer_ci95_pp": ci_w,
                                "improved": int((ef < e0).sum()), "worsened": int((ef > e0).sum()),
                                "changed": int(sum(o != g for o, g in zip(final, greedy))),
                                "perfect_damaged": nd, "damage_pct": 100 * nd / max(1, int(perfect.sum())),
                                "fold_weights": fw, "grid_size": len(W),
                                "full_fit_weights": {FEATS[q]: float(W[jf, q]) for q in range(len(FEATS))}}
        outs[name] = final
        s = res["systems"][name]
        print(f"{a.corpus} {name:13s} CER {s['cer']:.3f} WER {s['wer']:.2f} dCER {s['d_cer_pp']:+.3f} {['%.3f' % x for x in ci_c]} "
              f"imp/wor {s['improved']}/{s['worsened']} dmg {nd} ({s['damage_pct']:.2f}%)", flush=True)
    if "lm_byt5" in outs:
        res["lm_byt5_vs_lm_ci95_pp"] = bootstrap(groups, outs["lm"], outs["lm_byt5"], ref)[0]
        res["lm_byt5_safe_vs_lm_safe_ci95_pp"] = bootstrap(groups, outs["lm_safe"], outs["lm_byt5_safe"], ref)[0]
    passing = {n: res["systems"][n] for n in CANDIDATES if n in res["systems"]
               and res["systems"][n]["d_cer_pp"] < 0 and res["systems"][n]["d_cer_ci95_pp"][1] < 0
               and res["systems"][n]["damage_pct"] <= 1.0 + EPS}
    res["passing"] = sorted(passing)
    adopted = None
    lm_pass = [n for n in passing if "byt5" not in n]
    best_lm = min(lm_pass, key=lambda n: passing[n]["cer"]) if lm_pass else None
    if passing:
        adopted = min(passing, key=lambda n: passing[n]["cer"])
        if "byt5" in adopted and best_lm:
            ci = bootstrap(groups, outs[best_lm], outs[adopted], ref)[0]
            res["byt5_vs_best_lm_ci95_pp"] = {"vs": best_lm, "ci": ci}
            if not ci[1] < 0:
                adopted = best_lm
    res["adopted"] = adopted
    os.makedirs(RES, exist_ok=True)
    json.dump(res, open(os.path.join(RES, f"select_{a.corpus}.json"), "w"), indent=1)
    if adopted:
        json.dump({"corpus": a.corpus, "system": adopted, "weights": res["systems"][adopted]["full_fit_weights"]},
                  open(os.path.join(CACHE, f"adopted_{a.corpus}.json"), "w"), indent=1)
    elif os.path.exists(os.path.join(CACHE, f"adopted_{a.corpus}.json")):
        os.remove(os.path.join(CACHE, f"adopted_{a.corpus}.json"))
    print("copy", res["copy"], "oracle", round(res["oracle_cer"], 3), "passing", res["passing"], "ADOPTED", adopted)


# ---------------------------------------------------------------- application inside the frozen pipelines

def make_rescore_decode(corpus, dev):
    ad = json.load(open(os.path.join(CACHE, f"adopted_{corpus}.json")))
    w = np.array([ad["weights"][k] for k in FEATS])
    lms = build_lms(corpus)
    byt5 = load_byt5(corpus, dev) if w[FEATS.index("byt5")] else None
    stats = {"system": ad["system"], "weights": ad["weights"], "crops": 0, "changed": 0}

    def rescore_decode(models, images_per_model, image_hw, level, cap=400):
        assert not getattr(rescore_decode, "want_scores", False), "layout stream not supported"
        from hand_paper_v1.datasets.read2016 import load_charset  # noqa: F401
        g = ensemble_beam(models, images_per_model, image_hw, level, K=1, cap=cap)
        rescore_decode.hit_cap = list(ensemble_beam.hit_cap)
        nb = ensemble_beam(models, images_per_model, image_hw, level, K=NB, cap=cap)
        out = []
        for gi, hs in zip(g, nb):
            gids, graw = list(gi[0][0]), gi[0][1]
            cands, ll = [tuple(gids)], [graw]
            for ids, raw, _, _ in hs:
                if tuple(ids) not in cands:
                    cands.append(tuple(ids)); ll.append(raw)
            out.append((cands, ll))
        cs = rescore_decode.charset
        res = []
        texts = [["".join(cs[t] for t in c) for c in cands] for cands, _ in out]
        bys = byt5_scores(byt5, [t for ts in texts for t in ts], dev) if byt5 is not None else None
        k = 0
        for (cands, ll), ts in zip(out, texts):
            by = bys[k:k + len(ts)] if bys is not None else None
            k += len(ts)
            f = features(ts, ll, ts[0], lms, by)
            j = int(np.argmax(f @ w))
            stats["crops"] += 1; stats["changed"] += j != 0
            res.append(list(cands[j]))
        rescore_decode.last_scores = None
        rescore_decode.last_greedy = [list(c[0]) for c, _ in out]      # beam-1 ids (side channel)
        return res
    rescore_decode.stats = stats
    return rescore_decode


def cmd_pipeline(a):
    """ on validation; (author approval, disclosed round): the same code path with --split test,
    run under HAND_FINAL_TEST so that the frozen evaluator's require_final_test guard creates the round marker."""
    import atexit
    from hand_paper_v1.datasets.read2016 import load_charset
    dev = torch.device("cuda")
    fr = freeze(a.corpus)
    ck = torch.load(os.path.join(ROOT, fr["recognizer_ensemble"][0]["path"]), map_location="cpu", weights_only=False)
    rd = make_rescore_decode(a.corpus, dev)
    rd.charset = load_charset(ck["config"])
    rec = [r["path"] for r in fr["recognizer_ensemble"]]
    test = a.split != "valid"
    if test:
        assert a.name, "--name is required for a test run"
        assert os.environ.get("HAND_FINAL_TEST"), "test runs need HAND_FINAL_TEST (freeze record)"
    t0 = time.time()
    extra = {}
    if a.target == "line":
        import hand_paper_v1.analysis.line_ensemble as mod
        frozen_decode = mod.ensemble_decode
        cs = rd.charset
        cap = {"greedy": [], "frozen": [], "rescored": [], "G": None}

        def line_decode(models, images_per_model, image_hw, level, cap_=400):
            ids = rd(models, images_per_model, image_hw, level, cap=cap_)
            fz = frozen_decode(models, images_per_model, image_hw, level, cap=cap_)   # frozen greedy, same batch
            cap["rescored"] += ["".join(cs[t] for t in s) for s in ids]
            cap["greedy"] += ["".join(cs[t] for t in s) for s in rd.last_greedy]
            cap["frozen"] += ["".join(cs[t] for t in s) for s in fz]
            return ids
        frozen_metrics = mod.text_metrics

        def text_metrics_capture(P, G):
            assert P == cap["rescored"], "line_ensemble must score exactly the rescored outputs"
            cap["G"] = list(G)
            return frozen_metrics(P, G)
        mod.text_metrics = text_metrics_capture
        mod.ensemble_decode = line_decode
        sys.argv = ["le", "--split", a.split, "--name", a.name or f"fpp_{a.corpus}_line", "--ckpts", *rec]
        mod.main()
        G = cap["G"]
        mg, mf, mr = (frozen_metrics(cap[k], G) for k in ("greedy", "frozen", "rescored"))
        extra = {"lines": len(G), "beam1_vs_frozen_greedy_mismatches": sum(x != y for x, y in zip(cap["greedy"], cap["frozen"])),
                 "greedy_beam1": {"cer": mg["cer_dan"] * 100, "wer": mg["wer_dan"] * 100},
                 "frozen_greedy": {"cer": mf["cer_dan"] * 100, "wer": mf["wer_dan"] * 100},
                 "rescored": {"cer": mr["cer_dan"] * 100, "wer": mr["wer_dan"] * 100},
                 "lines_changed": sum(x != y for x, y in zip(cap["rescored"], cap["greedy"]))}
        print("LINE", json.dumps(extra), flush=True)
        os.makedirs(RES, exist_ok=True)
        json.dump({**rd.stats, "target": "line", "split": a.split, **extra, "seconds": time.time() - t0},
                  open(os.path.join(RES, f"pipeline_{a.corpus}_line_{a.split}_stats.json"), "w"), indent=1)
        return
    if a.target == "paragraph":
        import hand_paper_v1.analysis.factorized_pipeline as mod
        par = fr["levels"]["paragraph"]
        loc = ",".join(l["path"] for l in par["localizer"])
        sys.argv = ["fp", "--localizer", loc, "--line-ckpts", *rec, "--split", a.split, "--thr", str(par["thr"]),
                    "--name", a.name or f"fpp_{a.corpus}_paragraph"]
    else:
        assert a.corpus == "READ"
        r2 = freeze_r2 = json.load(open(os.path.join(ROOT, "experiments", "arxiv_v1_reconstruction", "FINAL_SUBMISSION_FREEZE_R2.json")))
        assert os.environ.get("HAND_RECOGNIZERS") == ",".join(rec), "set HAND_RECOGNIZERS/HAND_LOCALIZERS/HAND_LOC_THR (R2)"
        loc = ",".join(l["path"] for l in freeze_r2["localizer"])
        if a.target == "single":
            import hand_paper_v1.analysis.page_factorized as mod
            sys.argv = ["pf", "--split", "test" if test else "valid", "--name", a.name or "fpp_READ_single", "--localizer",
                        loc, "--thr", str(r2["thr"]), "--order", "learned_blocks", "--line-cap", "0.95,15"]
        else:
            import hand_paper_v1.analysis.double_page as mod
            sp = f"{a.target}_{'test' if test else 'valid'}"
            sys.argv = (["dp", "--split", sp, "--name", a.name or "fpp_READ"] if a.target == "double" else
                        ["dp", "--split", sp, "--name", a.name or "fpp_READ", "--modes", "O1,O2,T3A,T3B"])
    mod.ensemble_decode = rd
    suffix = "" if not test else f"_{a.split}"

    def dump():
        os.makedirs(RES, exist_ok=True)
        json.dump({**rd.stats, "target": a.target, "split": a.split, "seconds": time.time() - t0},
                  open(os.path.join(RES, f"pipeline_{a.corpus}_{a.target}{suffix}_stats.json"), "w"), indent=1)
    atexit.register(dump)
    mod.main()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["nbest", "byt5_train", "byt5_score", "select", "pipeline"])
    ap.add_argument("--corpus", required=True, choices=list(FREEZE))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--target", default="paragraph", choices=["line", "paragraph", "single", "double", "triple"])
    ap.add_argument("--split", default="valid", choices=["valid", "test"])
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    {"nbest": cmd_nbest, "byt5_train": cmd_byt5_train, "byt5_score": cmd_byt5_score, "select": cmd_select,
     "pipeline": cmd_pipeline}[a.cmd](a)


if __name__ == "__main__":
    main()
