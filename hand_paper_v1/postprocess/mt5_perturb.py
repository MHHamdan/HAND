"""Controlled OCR perturbation (PAPER_NEAR_DATA_RECONSTRUCTION).

v1 (v1:689, 1088-1090) perturbs OCR training inputs according to observed recognition errors but gives no probabilities or
sampling algorithm. Reconstruction: an empirical character-level OCR channel fitted on the **mT5-train** OOF pairs only
(alignment GT -> OCR, Levenshtein editops), then applied to mT5-train GT lines.

  fit       channel from mT5-train pairs: P(edit count | GT length bucket, count >= 1); operation shares (S / D / I);
            per-character substitution and deletion rates with the observed GT -> OCR confusion rows; inserted-character
            distribution. Saved (counts only) to experiments/mt5_recovery/perturb_channel_v1.json.
  generate  for every mT5-train line, K deterministic variants (seed = f(sample_id, k)), each with >= 1 edit:
            sample k ~ P(count | bucket); per edit sample the operation from the S / D / I shares; substitution: position
            weighted by the per-character substitution rate, OCR character from that character's confusion row; deletion:
            position weighted by the per-character deletion rate; insertion: uniform position, character from the
            inserted-character distribution. Target = untouched GT. -> outputs/mt5_recovery/pairs_perturbed_v1.json
  audit     synthetic vs real mT5-train channel (CER, WER, S/D/I, exact lines, edits per line, CER by length, confusions)

    python -m hand_paper_v1.postprocess.mt5_perturb fit
    python -m hand_paper_v1.postprocess.mt5_perturb generate --variants 3
    python -m hand_paper_v1.postprocess.mt5_perturb audit
"""
import argparse
import hashlib
import json
import os
import random
from collections import Counter, defaultdict

import Levenshtein
import numpy as np

from hand_paper_v1.postprocess.mt5_recovery import CK, OUT, error_profile, split_rows
from hand_paper_v1.training.provenance import ROOT, sha256_file

BUCKETS = ((0, 10), (10, 20), (20, 30), (30, 40), (40, 10 ** 9))
CHANNEL = os.path.join(OUT, "perturb_channel_v1.json")
CORPUS = os.path.join(CK, "pairs_perturbed_v1.json")


def bucket(n):
    return next(f"{lo}-{hi if hi < 10 ** 9 else 'inf'}" for lo, hi in BUCKETS if lo <= n < hi)


def _train_rows():
    rows = json.load(open(os.path.join(CK, "pairs_oofc.json")))["rows"]
    tr, _, _ = split_rows(rows)
    return tr


def cmd_fit(a):
    tr = _train_rows()
    count_by_bucket = defaultdict(Counter)
    ops = Counter()
    gt_freq, sub_from, del_from, ins = Counter(), defaultdict(Counter), Counter(), Counter()
    for r in tr:
        g, o = r["tgt"], r["src"]
        gt_freq.update(g)
        e = Levenshtein.editops(g, o)                        # GT -> OCR: how the recognizer corrupts the truth
        if e:
            count_by_bucket[bucket(len(g))][len(e)] += 1
        for op, i, j in e:
            if op == "replace":
                ops["S"] += 1; sub_from[g[i]][o[j]] += 1
            elif op == "delete":
                ops["D"] += 1; del_from[g[i]] += 1
            else:
                ops["I"] += 1; ins[o[j]] += 1
    ch = {"fitted_on": "mT5-train OOF pairs only (splits/mt5_train_scans.json)", "n_pairs": len(tr),
          "n_pairs_with_errors": sum(sum(c.values()) for c in count_by_bucket.values()),
          "edit_count_given_bucket_ge1": {b: dict(sorted(c.items())) for b, c in sorted(count_by_bucket.items())},
          "operation_counts": dict(ops), "gt_char_freq": dict(gt_freq),
          "substitutions": {c: dict(v) for c, v in sub_from.items()}, "deletions": dict(del_from), "insertions": dict(ins)}
    json.dump(ch, open(CHANNEL, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in ch.items() if k in ("n_pairs", "n_pairs_with_errors", "operation_counts",
                                                           "edit_count_given_bucket_ge1")}, indent=1))


def corrupt(gt, ch, rng):
    """One synthetic OCR string with >= 1 edit and its operation list."""
    cnt = ch["edit_count_given_bucket_ge1"].get(bucket(len(gt))) or {"1": 1}
    ks, ws = zip(*[(int(k), v) for k, v in cnt.items()])
    k = rng.choices(ks, ws)[0]
    opn, opw = zip(*ch["operation_counts"].items())
    s, done = list(gt), []
    freq = ch["gt_char_freq"]
    sub_rate = {c: sum(v.values()) / freq[c] for c, v in ch["substitutions"].items() if freq.get(c)}
    del_rate = {c: v / freq[c] for c, v in ch["deletions"].items() if freq.get(c)}
    ins_c, ins_w = zip(*ch["insertions"].items())
    tries = 0
    while len(done) < k and tries < 50 * k:
        tries += 1
        op = rng.choices(opn, opw)[0]
        if op == "S":
            w = [sub_rate.get(c, 0.0) for c in s]
            if not sum(w):
                continue
            i = rng.choices(range(len(s)), w)[0]
            row = ch["substitutions"][s[i]]
            new = rng.choices(list(row), list(row.values()))[0]
            done.append(["S", i, s[i], new]); s[i] = new
        elif op == "D":
            w = [del_rate.get(c, 0.0) for c in s]
            if not sum(w) or len(s) <= 1:
                continue
            i = rng.choices(range(len(s)), w)[0]
            done.append(["D", i, s[i], ""]); del s[i]
        else:
            i = rng.randrange(len(s) + 1)
            c = rng.choices(ins_c, ins_w)[0]
            done.append(["I", i, "", c]); s.insert(i, c)
    out = " ".join("".join(s).split())                       # whitespace as the recognizer emits it (single spaces, no edge spaces)
    return (out, done) if out != gt and out else (None, done)


def cmd_generate(a):
    ch = json.load(open(CHANNEL))
    tr = _train_rows()
    rows = []
    for r in tr:
        for v in range(a.variants):
            seed = int(hashlib.sha256(f"perturb_v1|{r['sample_id']}|{v}".encode()).hexdigest()[:12], 16)
            rng = random.Random(seed)
            out = None
            for attempt in range(20):
                out, ops = corrupt(r["tgt"], ch, rng)
                if out:
                    break
            if not out:
                continue
            rows.append({"sample_id": f"{r['sample_id']}#p{v}", "source_sample_id": r["sample_id"], "scan": r["scan"],
                         "fold": r["fold"], "variant": v, "src": out, "tgt": r["tgt"], "n_edits": len(ops), "ops": ops,
                         "seed": seed, "synthetic": True})
    json.dump({"meta": {"channel": os.path.relpath(CHANNEL, ROOT), "channel_sha256": sha256_file(CHANNEL),
                        "variants": a.variants, "rule": "see module docstring"}, "rows": rows},
              open(CORPUS, "w"), ensure_ascii=False)
    man = {"corpus": os.path.relpath(CORPUS, ROOT), "sha256": sha256_file(CORPUS), "rows": len(rows),
           "variants": a.variants, "channel": os.path.relpath(CHANNEL, ROOT), "channel_sha256": sha256_file(CHANNEL),
           "source": "mT5-train GT lines only; mT5-dev never used"}
    json.dump(man, open(os.path.join(OUT, "pairs_perturbed_v1.manifest.json"), "w"), indent=1)
    print(json.dumps(man, indent=1))


def cmd_audit(a):
    real = _train_rows()
    syn = json.load(open(CORPUS))["rows"]
    res = {}
    for name, rows in (("real_mt5_train", real), ("synthetic_v1_all", syn),
                       ("synthetic_v1_variant0", [r for r in syn if r["variant"] == 0])):
        p = error_profile(rows)
        e = [Levenshtein.distance(r["src"], r["tgt"]) for r in rows]
        p["edits_per_line"] = {"mean": float(np.mean(e)), "median": float(np.median(e)), "p90": float(np.quantile(e, .9))}
        err = [x for x in e if x]
        p["edits_per_erroneous_line"] = {"mean": float(np.mean(err)), "median": float(np.median(err)), "p90": float(np.quantile(err, .9))}
        res[name] = p
    r_, s_ = res["real_mt5_train"], res["synthetic_v1_all"]
    tot = lambda p: p["S"] + p["D"] + p["I"]
    share = lambda p: {k: p[k] / tot(p) for k in "SDI"}
    top_r = {k for k, _ in r_["top_substitutions_gt_to_ocr"][:15]}
    top_s = {k for k, _ in s_["top_substitutions_gt_to_ocr"][:15]}
    res["comparison"] = {"sdi_share_real": share(r_), "sdi_share_synthetic": share(s_),
                         "erroneous_line_edits_mean_real": r_["edits_per_erroneous_line"]["mean"],
                         "erroneous_line_edits_mean_synthetic": s_["edits_per_erroneous_line"]["mean"],
                         "top15_substitution_overlap": len(top_r & top_s)}
    json.dump(res, open(os.path.join(OUT, "perturb_v1_audit.json"), "w"), indent=1, ensure_ascii=False)
    for k in ("real_mt5_train", "synthetic_v1_all"):
        p = res[k]
        print(k, {q: (round(p[q], 4) if isinstance(p[q], float) else p[q]) for q in ("lines", "cer", "wer", "S", "D", "I",
                                                                                     "exact_line_accuracy")},
              p["edits_per_line"], {b: round(v["cer"], 4) for b, v in p["cer_by_line_length"].items()})
        print("   top subs", p["top_substitutions_gt_to_ocr"][:12])
        print("   top del", p["top_deleted_gt_chars"][:8], "top ins", p["top_inserted_ocr_chars"][:8])
    print(json.dumps(res["comparison"], indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "generate", "audit"])
    ap.add_argument("--variants", type=int, default=3)
    a = ap.parse_args()
    {"fit": cmd_fit, "generate": cmd_generate, "audit": cmd_audit}[a.cmd](a)


if __name__ == "__main__":
    main()
