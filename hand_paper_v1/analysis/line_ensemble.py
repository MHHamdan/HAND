"""Line-recognizer logit ensemble (architecture recovery: an inference-time
multi-model ensemble, not part of v1). Greedy decoding where every step averages the log-softmax of K line
checkpoints, each with its own encoder and incremental decoder cache. Validation lines only.

    python -m hand_paper_v1.analysis.line_ensemble --ckpts A.pt B.pt C.pt --name ens3
"""
import argparse
import itertools
import json
import os

import torch

from hand_paper_v1.datasets.read2016 import READ2016Level, collate, load_charset, set_canvas
from hand_paper_v1.metrics.text import text_metrics
from hand_paper_v1.models.hand import HANDModel
from hand_paper_v1.models.hierarchical_fusion import HANDCombinedCrossAttention
from hand_paper_v1.training.provenance import ROOT


LINE_CAP = {"r_cap": None, "margin": None}   # crop-dependent line cap (set by set_line_cap); None = off


def set_line_cap(r_cap, margin):
    LINE_CAP.update(r_cap=r_cap, margin=margin)


def line_caps(models, image_hw, cap):
    """Reference-free per-crop cap = ceil(r_cap * W_f) + margin from the crop's encoded width W_f (after the
    canvas fit), never above the global cap."""
    if not LINE_CAP["r_cap"]:
        return [cap] * len(image_hw)
    import math
    from hand_paper_v1.models.encoder import LEVEL_TO_SCALE, HANDEncoder
    enc = models[0].encoder
    extra = enc.head_for(LEVEL_TO_SCALE["line"]).extra_width_stride
    return [min(cap, math.ceil(LINE_CAP["r_cap"] * HANDEncoder.feature_size(int(h), int(w), enc.trunk_width_reduction,
                                                                             extra)[1]) + LINE_CAP["margin"])
            for h, w in image_hw]


@torch.no_grad()
def ensemble_decode(models, images_per_model, image_hw, level, cap=400):
    """Greedy ensemble decoding. Opt-in side channel (does not touch the decoded ids): when
    ensemble_decode.want_scores is True, ensemble_decode.last_scores holds, per sample, the per-emitted-symbol
    confidence = mean over the K models of the softmax probability of the chosen symbol."""
    caps = line_caps(models, image_hw, cap) if level == "line" else [cap] * len(image_hw)
    ensemble_decode.hit_cap = [False] * len(image_hw)
    want = getattr(ensemble_decode, "want_scores", False)
    sc = [[] for _ in range(len(image_hw))]
    encs, attns = [], []
    for m, x in zip(models, images_per_model):
        encs.append(m.encode(x, image_hw, level, 10 ** 9))
        a = [z for z in m.modules() if isinstance(z, HANDCombinedCrossAttention)]
        for z in a:
            z.kv_memo = {}
        attns.append(a)
    dec0 = models[0].decoder
    B = images_per_model[0].shape[0]
    dev = images_per_model[0].device
    last = torch.full((B, 1), dec0.sot, dtype=torch.long, device=dev)
    caches = [[] for _ in models]
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    out = [[] for _ in range(B)]
    for step in range(max(caps)):
        for i in range(B):
            if not done[i] and step >= caps[i]:
                done[i] = True
                ensemble_decode.hit_cap[i] = True
        if done.all():
            break
        lp = 0
        per = []
        for m, (lv, kp, c, st), cache in zip(models, encs, caches):
            lsm = torch.log_softmax(m.decoder.step(last, cache, lv, kp, st).float(), -1)
            lp = lp + lsm
            if want:
                per.append(lsm)
        nxt = lp.argmax(-1)
        last = nxt[:, None]
        if want:
            conf = torch.stack([q.gather(-1, nxt[:, None])[:, 0] for q in per]).exp().mean(0).tolist()
        for i in range(B):
            if not done[i]:
                if int(nxt[i]) == dec0.eot:
                    done[i] = True
                else:
                    out[i].append(int(nxt[i]))
                    if want:
                        sc[i].append(conf[i])
        if done.all():
            break
    for i in range(B):
        ensemble_decode.hit_cap[i] = ensemble_decode.hit_cap[i] or not bool(done[i])
    for a in attns:
        for z in a:
            z.kv_memo = None
    ensemble_decode.last_scores = sc if want else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--subsets", action="store_true", help="also every subset of size >= 2")
    ap.add_argument("--split", default="valid", choices=["valid", "test"])
    ap.add_argument("--also-single", type=int, nargs="*", default=[],
                    help="indices of --ckpts also scored alone in the same pass (final test: one opening)")
    a = ap.parse_args()
    from hand_paper_v1.analysis.final_test import require_final_test
    require_final_test(a.split, "line")
    assert not (a.split == "test" and a.subsets), "no subset search on the test split"
    dev = torch.device("cuda")
    cks = [torch.load(os.path.join(ROOT, p), map_location="cpu", weights_only=False) for p in a.ckpts]
    cs = load_charset(cks[0]["config"])            # the checkpoints' corpus (READ 2016 when absent)
    assert all(load_charset(ck["config"]) == cs for ck in cks), "line checkpoints of different corpora"
    models, cfgs = [], []
    for ck in cks:
        cfg = ck["config"]
        m = HANDModel(cfg, len(cs)).to(dev)
        m.load_state_dict(ck["model"])
        m.eval()
        models.append(m); cfgs.append(cfg)
    set_canvas(cfgs[0])
    va = READ2016Level("line", a.split, cfgs[0], cs)
    dl = torch.utils.data.DataLoader(va, batch_size=32, shuffle=False, num_workers=6, collate_fn=lambda b: collate(b, len(cs)))
    batches = list(dl)
    res = {}
    combos = [tuple(range(len(models)))]
    combos += [(i,) for i in a.also_single]
    if a.subsets:
        combos = [c for r in range(1, len(models) + 1) for c in itertools.combinations(range(len(models)), r)]
    for combo in combos:
        P, G = [], []
        for b in batches:
            x = b["images"].to(dev)
            ids = ensemble_decode([models[i] for i in combo], [x] * len(combo), b["image_hw"], "line")
            P += ["".join(cs[t] for t in s) for s in ids]
            G += b["texts"]
        met = text_metrics(P, G)
        key = "+".join(os.path.basename(os.path.dirname(a.ckpts[i])) for i in combo)
        res[key] = {"cer": met["cer_dan"], "wer": met["wer_dan"]}
        print(key, res[key], flush=True)
    os.makedirs(os.path.join(ROOT, "experiments", "paragraph_recovery", "eval"), exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, "experiments", "paragraph_recovery", "eval", f"line_ensemble_{a.name}_{a.split}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
