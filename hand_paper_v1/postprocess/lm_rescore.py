"""Language-model rescoring of recognizer N-best lists.

Classic HTR post-processing: the out-of-fold recognizer proposes an N-best list, an mT5 corrector (T2_DAPT, N-best input)
adds proposals, and every candidate y is scored by a weighted sum of
  - log p_OCR(y | image)        out-of-fold recognizer, teacher-forced (the line's own OOF recognizer)
  - log p_T2(y | 4-best input)  T2_DAPT mT5 corrector
  - log p_char(y)               interpolated Kneser-Ney character n-gram LM
  - log p_word(y), #OOV words   interpolated Kneser-Ney word bigram LM (in-vocabulary words) and an OOV count
  - |y|                         length
Both LMs are fitted on the GT lines of the **mT5-train scans only** (mT5-dev scans never seen). Weights are chosen on a grid by
2-fold cross-fitting over mT5-dev scans (each half decoded with the weights tuned on the other half); the selection is evaluated
out-of-fold. Official validation and READ test are not used.

    python -m hand_paper_v1.postprocess.lm_rescore cands --k 16 --tag L1
    python -m hand_paper_v1.postprocess.lm_rescore select --tag L1
"""
import argparse
import itertools
import json
import math
import os
from collections import Counter, defaultdict

import numpy as np
import torch

from hand_paper_v1.postprocess.mt5_recovery import CK, NBEST_SEP, OOF_CKPT, OUT, _load, correction_metrics, split_rows
from hand_paper_v1.postprocess.mt5_tune import ocr_nbest, scan_bootstrap
from hand_paper_v1.training.provenance import ROOT

LM_DIR = os.path.join(OUT, "lm")


class KNLM:
    """Interpolated Kneser-Ney n-gram LM over arbitrary token sequences (discount 0.75)."""

    def __init__(self, seqs, n, d=0.75):
        self.n, self.d = n, d
        self.c = [defaultdict(Counter) for _ in range(n)]          # c[k][context of len k][token]
        self.cont = defaultdict(set)                                # continuation contexts per token (unigram KN)
        for s in seqs:
            t = ["<s>"] * (n - 1) + list(s) + ["</s>"]
            for i in range(n - 1, len(t)):
                for k in range(n):
                    self.c[k][tuple(t[i - k:i])][t[i]] += 1
                self.cont[t[i]].add(t[i - 1])
        self.ncont = sum(len(v) for v in self.cont.values())
        self.vocab = set(self.cont)
        self.tot = [{ctx: sum(v.values()) for ctx, v in ck.items()} for ck in self.c]
        self.types = [{ctx: len(v) for ctx, v in ck.items()} for ck in self.c]

    def prob(self, ctx, w):
        p = (len(self.cont.get(w, ())) + 1) / (self.ncont + len(self.vocab) + 1)   # add-one floor for unseen tokens
        for k in range(1, self.n):
            h = tuple(ctx[-k:]) if k else ()
            tot = self.tot[k].get(h)
            if not tot:
                continue
            cw = self.c[k][h].get(w, 0)
            p = max(cw - self.d, 0) / tot + self.d * self.types[k][h] / tot * p
        return p

    def logprob(self, s):
        t = ["<s>"] * (self.n - 1) + list(s) + ["</s>"]
        return sum(math.log(self.prob(t[i - self.n + 1:i], t[i])) for i in range(self.n - 1, len(t)))


def build_lms(char_n=7):
    rows = json.load(open(os.path.join(CK, "pairs_oofc.json")))["rows"]
    tr, _, _ = split_rows(rows)
    texts = [r["tgt"] for r in tr]
    clm = KNLM(texts, char_n)
    wlm = KNLM([t.split() for t in texts], 2)
    vocab = Counter(w for t in texts for w in t.split())
    return clm, wlm, vocab


def cmd_cands(a):
    from hand_paper_v1.datasets.read2016 import READ2016Level, load_charset, pad_images, set_canvas
    from hand_paper_v1.models.hand import HANDModel
    from hand_paper_v1.postprocess.mt5 import hand_loglik, mt5_scores
    dev = torch.device("cuda")
    cs = load_charset(); idx = {c: i for i, c in enumerate(cs)}
    rows = json.load(open(os.path.join(CK, "pairs_oofc.json")))["rows"]
    _, dv, _ = split_rows(rows)
    nb = json.load(open(os.path.join(CK, "nbest_oofc.json")))["nbest"]
    codec, t2 = _load(os.path.join(CK, a.t2, "best"), dev); t2.eval()
    out = []
    for rf in ("A", "B"):
        ck = torch.load(os.path.join(ROOT, OOF_CKPT[rf]), map_location="cpu", weights_only=False)
        set_canvas(ck["config"])
        hand = HANDModel(ck["config"], len(cs)).to(dev); hand.load_state_dict(ck["model"]); hand.eval()
        ds = READ2016Level("line", f"oof_{'B' if rf == 'A' else 'A'}", ck["config"], cs)
        pos = {it["name"]: i for i, it in enumerate(ds.items)}
        for r in [r for r in dv if r["recogniser_fold"] == rf]:
            img = ds[pos[r["sample_id"]]]["image"]
            x, hw = pad_images([img], "line")
            ocr = ["".join(cs[t] for t in s) for s in ocr_nbest(hand, x.to(dev), hw, a.k)]
            inp = NBEST_SEP.join(nb[r["sample_id"]])
            enc = torch.tensor([codec.encode(inp, 128)], device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                g = t2.generate(input_ids=enc, attention_mask=torch.ones_like(enc), max_new_tokens=60, num_beams=8,
                                num_return_sequences=8, do_sample=False)
            mt = [codec.decode(z.tolist()) for z in g]
            cands = [c for c in dict.fromkeys([r["src"]] + ocr + mt) if c.strip()]
            hl = hand_loglik(hand, img, tuple(img.shape[1:]), cands, idx, dev)
            cands = [c for c in cands if c in hl]
            out.append({"sample_id": r["sample_id"], "scan": r["scan"], "src": r["src"], "tgt": r["tgt"], "cands": cands,
                        "from_ocr": [c in ocr for c in cands], "from_t2": [c in mt for c in cands],
                        "ocr_ll": [hl[c] for c in cands], "t2_ll": mt5_scores(t2, codec, inp, cands, 128)})
            if len(out) % 100 == 0:
                print("cands", len(out), flush=True)
        del hand; torch.cuda.empty_cache()
    os.makedirs(os.path.join(CK, "lm"), exist_ok=True)
    json.dump({"k": a.k, "t2": a.t2, "rows": out}, open(os.path.join(CK, "lm", f"cands_{a.tag}.json"), "w"), ensure_ascii=False)
    print("written", len(out))


FEATS = ("ocr_ll", "t2_ll", "char_lm", "word_lm", "n_oov", "length")
GRIDS = {"g1": {"t2_ll": [0, 0.1, 0.2, 0.3, 0.5], "char_lm": [0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0],
                "word_lm": [0, 0.1, 0.2, 0.3], "n_oov": [0, -0.5, -1, -2], "length": [0, 0.5, 1, 2]},
         "g2": {"t2_ll": [0, 0.2, 0.5], "char_lm": [0, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0],
                "word_lm": [0, 0.1, 0.2, 0.3, 0.5, 0.8], "n_oov": [0, -1, -2, -3], "length": [0, 0.5, 1, 2, 3]}}
GRID = GRIDS["g1"]


def cmd_select(a):
    import Levenshtein
    d = json.load(open(os.path.join(CK, "lm", f"cands_{a.tag}.json")))
    rows = d["rows"]
    global GRID
    GRID = GRIDS[a.grid]
    clm, wlm, vocab = build_lms(a.char_n)
    F, E = [], []
    for r in rows:
        f = []
        for k, c in enumerate(r["cands"]):
            ws = c.split()
            inv = [w for w in ws if w in vocab]
            f.append([r["ocr_ll"][k], r["t2_ll"][k], clm.logprob(c), wlm.logprob(inv) if inv else 0.0,
                      len(ws) - len(inv), len(c)])
        F.append(np.array(f)); E.append(np.array([Levenshtein.distance(c, r["tgt"]) for c in r["cands"]]))
    src, ref = [r["src"] for r in rows], [r["tgt"] for r in rows]
    scans = [r["scan"] for r in rows]
    us = sorted(set(scans)); fold = np.array([us.index(x) % 2 for x in scans])
    perfect = np.array([s_ == g for s_, g in zip(src, ref)])
    combos = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]

    def choose(w, sel):
        wv = np.array([1.0] + [w[k] for k in FEATS[1:]])
        return {i: int(np.argmax(F[i] @ wv)) for i in np.where(sel)[0]}

    def cost(w, sel, max_dmg=None):
        ch = choose(w, sel)
        e = sum(E[i][k] for i, k in ch.items())
        if max_dmg is not None:
            dm = sum(1 for i, k in ch.items() if perfect[i] and rows[i]["cands"][k] != src[i])
            if 100 * dm / max(1, int((sel & perfect).sum())) > max_dmg:
                return float("inf")
        return e
    results = {}
    for name, max_dmg in (("unconstrained", None), ("safe_le_1pct", 1.0)):
        final, chosen = list(src), []
        for f in (0, 1):
            tune, test = fold != f, fold == f
            w = min(combos, key=lambda w: (cost(w, tune, max_dmg), sum(abs(v) for v in w.values())))
            chosen.append({"fold": f, "weights": w})
            for i, k in choose(w, test).items():
                final[i] = rows[i]["cands"][k]
        m = correction_metrics(src, final, ref)
        ci_c, ci_w = scan_bootstrap(src, final, ref, scans)
        results[name] = {"folds": chosen, **{k: m[k] for k in ("output_cer", "output_wer", "improved", "worsened",
                                                                 "perfect_inputs", "perfect_inputs_damaged",
                                                                 "incorrect_fully_corrected", "edits_useful", "edits_harmful",
                                                                 "correction_precision", "correction_recall")},
                         "d_cer_ci95_pp": ci_c, "d_wer_ci95_pp": ci_w}
    ablate = {}
    for nm, keep in (("ocr_only", ()), ("ocr+char_lm", ("char_lm", "length")), ("ocr+word_lm", ("word_lm", "n_oov", "length")),
                     ("ocr+t2", ("t2_ll",)), ("ocr+char+word", ("char_lm", "word_lm", "n_oov", "length"))):
        final = list(src)
        sub = [w for w in combos if all(w[k] == 0 for k in GRID if k not in keep)]
        for f in (0, 1):
            tune, test = fold != f, fold == f
            w = min(sub, key=lambda w: (cost(w, tune), sum(abs(v) for v in w.values())))
            for i, k in choose(w, test).items():
                final[i] = rows[i]["cands"][k]
        m = correction_metrics(src, final, ref)
        ablate[nm] = {"cer": m["output_cer"], "wer": m["output_wer"], "perfect_damaged": m["perfect_inputs_damaged"],
                      "d_cer_ci95_pp": scan_bootstrap(src, final, ref, scans)[0]}
    oracle = [min(r["cands"], key=lambda c: Levenshtein.distance(c, r["tgt"])) for r in rows]
    res = {"tag": a.tag, "k": d["k"], "char_n": a.char_n, "grid": GRID, "lines": len(rows),
           "cands_mean": float(np.mean([len(r["cands"]) for r in rows])),
           "copy": {"cer": correction_metrics(src, src, ref)["output_cer"], "wer": correction_metrics(src, src, ref)["output_wer"]},
           "oracle_cer": correction_metrics(src, oracle, ref)["output_cer"], "results": results, "ablation": ablate}
    os.makedirs(LM_DIR, exist_ok=True)
    res["grid_name"] = a.grid
    json.dump(res, open(os.path.join(LM_DIR, f"select_{a.tag}_n{a.char_n}_{a.grid}.json"), "w"), indent=1)
    print("copy", res["copy"], "oracle", round(res["oracle_cer"] * 100, 3), "cands/line", round(res["cands_mean"], 1))
    for k, v in results.items():
        print(k, {q: (round(x, 4) if isinstance(x, float) else x) for q, x in v.items() if q != "folds"}, [c["weights"] for c in v["folds"]])
    for k, v in ablate.items():
        print("ablation", k, {q: (round(x, 4) if isinstance(x, float) else x) for q, x in v.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cands", "select"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--t2", default="T2_DAPT_s0")
    ap.add_argument("--char-n", type=int, default=7)
    ap.add_argument("--grid", default="g1", choices=list(GRIDS))
    a = ap.parse_args()
    {"cands": cmd_cands, "select": cmd_select}[a.cmd](a)


if __name__ == "__main__":
    main()
