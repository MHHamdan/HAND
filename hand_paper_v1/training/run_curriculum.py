"""Five-level curriculum (arXiv v1 Sec. IV-B, Alg. 1): line -> paragraph -> single -> double -> triple page.

Per level l: batch B_l from Eq. 21; fresh optimiser; train with the full HAND objective; keep the best
validation checkpoint (validation CER, DAN definition); the next level starts from it (Eq. 20). The
encoder may start from our own CTC checkpoint (Alg. 1 l.1); the decoder is random (Alg. 1 l.2). Every
transition records loaded / missing / unexpected / shape-changed keys and validation before and after.
The test split is never touched here.

    CUDA_VISIBLE_DEVICES=0 flock /tmp/sparknet-gpu0.lock python -m hand_paper_v1.training.run_curriculum \
        --run-name smoke_curriculum --steps-per-level 200 --train-limit 32 --valid-limit 4

Checkpoints: outputs/arxiv_v1_reconstruction/<run>/<level>_best.pt (git-ignored).
Record: experiments/arxiv_v1_reconstruction/curriculum/<run>.json
"""
import argparse
import copy
import faulthandler
import json
import math
import os
import random
import signal
import time

import numpy as np
import torch

from hand_paper_v1.config import DEFAULT, ablation_overrides, add_ablation_args, load_config
from hand_paper_v1.datasets.read2016 import READ2016Level, collate, load_charset
from hand_paper_v1.training.ctc_pretrain import init_hand_encoder_from_ctc
from hand_paper_v1.training.curriculum import (LEVELS, batch_size, curriculum_dropout_scale, set_dropout_scale,
                                               transfer)
from hand_paper_v1.training.provenance import ROOT, run_provenance, sha256_file
from hand_paper_v1.training.trainer import HANDTrainer


def _hash(t):
    import hashlib
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]


def lr_multiplier(schedule, step, n_steps, cooldown_start=None):
    """Lr factor at `step` of a level capped at `n_steps` (constant / cosine / linear decay to 0).
     constant_then_linear: 1 until `cooldown_start`, then the linear schedule's value (1 - t/T), i.e. a
    drop to 1 - cooldown_start/T followed by linear decay to 0 at the cap (the R2C-AUG2COOL protocol)."""
    t = min(1.0, step / max(1, n_steps))
    if schedule == "constant_then_linear":
        if cooldown_start is None:                       # level without a declared cooldown: constant lr
            return 1.0
        return 1.0 if step < cooldown_start else 1.0 - t
    return {"constant": 1.0, "cosine": 0.5 * (1 + math.cos(math.pi * t)), "linear": 1.0 - t}[schedule]


def sanity_check(tr, valid, charset, n=4, cap=200):
    """Random/early-decoder diagnostic: fixed first-n validation samples, short cap; shape, EOS, finiteness only
    (no CER is used for anything)."""
    from hand_paper_v1.inference.decoder import greedy_decode
    b = collate([valid[i] for i in range(min(n, len(valid)))], len(charset))
    with torch.no_grad():
        tr.model.eval()
        logits, c = tr.model(b["images"].to(tr.device), b["image_hw"], b["tokens_in"].to(tr.device), b["level"])
    ids, _ = greedy_decode(tr.model, b["images"].to(tr.device), b["image_hw"], b["level"], cap)
    return {"samples": len(ids), "logits_shape": list(logits.shape), "logits_finite": bool(torch.isfinite(logits).all()),
            "complexity_finite": c is None or bool(torch.isfinite(c).all()),
            "eos_emitted": sum(len(x) < cap for x in ids), "decoded_lengths": [len(x) for x in ids], "cap": cap}


def transition_checks(model, prev, init_hashes, level):
    """Phase 19: tensors after transfer equal the previous level's best; scale head first used here still at its
    seeded initialisation if never trained; decoder and MSAP preserved."""
    from hand_paper_v1.models.encoder import LEVEL_TO_SCALE
    now = model.state_dict()
    equal = {k: torch.equal(now[k].cpu(), prev[k].cpu()) for k in prev if k in now}
    head = f"encoder.heads.scale_{LEVEL_TO_SCALE[level]}."
    head_keys = [k for k in now if k.startswith(head)]
    return {"all_transferable_loaded_exactly": all(equal.values()),
            "decoder_preserved": all(v for k, v in equal.items() if k.startswith("decoder.")),
            "msap_preserved": all(v for k, v in equal.items() if k.startswith("msap.")),
            "scale_head": head.rstrip("."),
            "scale_head_still_at_seeded_init": all(_hash(now[k]) == init_hashes[k] for k in head_keys)}


def main():
    faulthandler.register(signal.SIGUSR1)            # `kill -USR1 <pid>` dumps every thread's stack
    save_request = {"flag": False}                   # `kill -USR2 <pid>`: save latest weights + optimizer, keep running
    signal.signal(signal.SIGUSR2, lambda *_: save_request.__setitem__("flag", True))
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--levels", nargs="+", default=LEVELS)
    ap.add_argument("--steps-per-level", type=int, nargs="+", default=None, help="default: config curriculum.max_steps")
    ap.add_argument("--eval-every", type=int, default=None, help="default: config curriculum.eval_every")
    ap.add_argument("--train-limit", type=int, default=None)
    ap.add_argument("--valid-limit", type=int, default=None)
    ap.add_argument("--max-decode-tokens", type=int, default=None)
    ap.add_argument("--init-ctc", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=JSON",
                    help="declared assumption-study override, e.g. optimisation.optimizer='\"adamw\"'")
    ap.add_argument("--resume", default=None, metavar="LOG",
                    help="continue an interrupted single-level run from <run>/<level>_latest.pt; LOG is its stdout log, "
                         "whose evaluation lines restore the history, best and patience counter")
    ap.add_argument("--extension-patience", type=int, nargs=2, default=None, metavar=("AFTER_STEP", "N"),
                    help="budget-extension stop rule (2026-10-15): stop once N consecutive evaluations after "
                         "AFTER_STEP bring no new best validation CER; applies under every lr schedule")
    ap.add_argument("--snapshot-steps", type=int, nargs="*", default=[],
                    help="also keep a copy of the weights at these level steps (<level>_step<N>.pt)")
    ap.add_argument("--reset-step", action="store_true",
                    help="recovery: restart the global step (scheduled-sampling / penalty clock) at this level")
    ap.add_argument("--train-split", default="train", help="paragraph recovery: train_core (data/READ_2016/splits)")
    ap.add_argument("--valid-split", default="valid", help="paragraph recovery: dev_internal for frequent decisions")
    ap.add_argument("--init-level-ckpt", default=None, metavar="PT",
                    help="start the first listed level from this previous-level <level>_best.pt (Eq. 20 transfer, as "
                         "inside one curriculum run); restores the step and sample counters it was saved at")
    ap.add_argument("--config", default=DEFAULT, help="D-048: e.g. configs/arxiv_v1_rimes2011.yaml (default READ 2016)")
    add_ablation_args(ap)
    a = ap.parse_args()
    random.seed(a.seed), np.random.seed(a.seed), torch.manual_seed(a.seed)
    overrides = ablation_overrides(a)
    for kv in a.set:
        k, v = kv.split("=", 1)
        overrides[k] = json.loads(v)
    a.config = os.path.abspath(a.config)
    cfg, _ = load_config(a.config, overrides=overrides)
    from hand_paper_v1.datasets.read2016 import set_canvas
    set_canvas(cfg)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    charset = load_charset(cfg)
    from hand_paper_v1.inference.decoder import set_length_cap
    set_length_cap(cfg, charset)                                          # (off unless configured)
    tr = HANDTrainer(cfg, charset, dev)
    ckpt_dir = os.path.join(ROOT, "outputs", "arxiv_v1_reconstruction", a.run_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    launch = run_provenance(a.config, os.path.join(ROOT, cfg["data"]["split_manifest"]), a.seed)   # at launch
    record = {"run": a.run_name, "args": vars(a), "overrides": overrides, "levels": [],
              "parameters": sum(p.numel() for p in tr.model.parameters())}
    init_hashes = {k: _hash(v) for k, v in tr.model.state_dict().items()}     # seeded initialisation
    if a.init_ctc:
        record["ctc_init"] = init_hand_encoder_from_ctc(tr.model, a.init_ctc)
    elif cfg["pretraining"]["encoder_init"] == "own_ctc_checkpoint" and not a.resume and not a.init_level_ckpt:
        # Alg. 1 l.1: theta_e <- InitializeWeights(M_line). Running without --init-ctc is a declared deviation.
        record["ctc_init"] = {"deviation": "encoder randomly initialised: --init-ctc not given although "
                                           "pretraining.encoder_init = own_ctc_checkpoint (Alg. 1 l.1)"}
        print("WARNING: no --init-ctc; encoder random (deviation from Alg. 1 l.1, recorded)", flush=True)
    c = cfg["curriculum"]
    if a.steps_per_level is None:
        steps = [c["max_steps"][l] for l in a.levels]
    else:
        steps = a.steps_per_level if len(a.steps_per_level) == len(a.levels) else a.steps_per_level * len(a.levels)
    from hand_paper_v1.datasets.read2016 import synthetic_factory
    seen, epochs_done, best_state, t0 = 0, 0.0, None, time.time()
    if a.init_level_ckpt:                                 # Eq. 20 across runs: previous level's best checkpoint
        src = torch.load(a.init_level_ckpt, map_location="cpu", weights_only=False)
        best_state = {"model": src["model"], "path": os.path.relpath(os.path.abspath(a.init_level_ckpt), ROOT)}
        seen, epochs_done = src["valid"]["samples_seen"], src["valid"]["epoch"]   # curriculum dropout continues
        tr.step = 0 if a.reset_step else src["step"]      # single-level source: global step = its level step
        record["init_level_ckpt"] = {"path": best_state["path"], "sha256": sha256_file(a.init_level_ckpt),
                                     "level": src["level"], "step": src["step"], "samples_seen": seen}
    for li, (level, n_steps) in enumerate(zip(a.levels, steps)):
        rec = {"level": level}
        if best_state is not None:                       # Eq. 20: start from the previous level's best
            rec["transfer"] = transfer(tr.model, best_state["model"])
            rec["transfer"]["source"] = best_state["path"]
            rec["transfer"]["checks"] = transition_checks(tr.model, best_state["model"], init_hashes, level)
        train = READ2016Level(level, a.train_split, cfg, charset, limit=a.train_limit,
                              synthetic=synthetic_factory(cfg, a.seed, a.train_split if a.train_split.startswith("oof_") else "train")
                              if c["p_synthetic"][level] > 0 else None,
                              p_synthetic=c["p_synthetic"][level], augment=bool(c["augmentation"]))
        valid = READ2016Level(level, a.valid_split, cfg, charset, limit=a.valid_limit)
        B = batch_size(level, c["batch_b0"], c["batch_gamma"], c["batch_min"])
        rec.update({"batch_size": B, "effective_batch": B, "gradient_accumulation": 1,
                    "n_train": len(train), "n_valid": len(valid)})
        workers = c["loader_workers"]
        loader = torch.utils.data.DataLoader(train, batch_size=B, shuffle=True, num_workers=workers, drop_last=False,
                                             collate_fn=lambda b: collate(b, len(charset)), persistent_workers=True,
                                             worker_init_fn=lambda w: (random.seed(a.seed * 1000 + w + li * 100),
                                                                       np.random.seed(a.seed * 1000 + w + li * 100)))
        vb = {"line": 32, "paragraph": 16, "single_page": 4, "double_page": 2, "triple_page": 1}[level]
        vloader = torch.utils.data.DataLoader(valid, batch_size=vb, shuffle=False, num_workers=4,
                                              collate_fn=lambda b: collate(b, len(charset)))
        o = cfg["optimisation"]
        opt_cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[o["optimizer"]]
        scales = o.get("lr_scale") or {}                  # recovery: per-module lr multipliers (default all 1)
        groups = {}
        for n, prm in tr.model.named_parameters():
            groups.setdefault(float(scales.get(n.split(".")[0], 1.0)), []).append(prm)
        tr.optimizer = opt_cls([{"params": ps, "scale": k} for k, ps in groups.items()], lr=o["lr"],
                               weight_decay=o["weight_decay"])
        for g in tr.optimizer.param_groups:
            g["lr"] = o["lr"] * g["scale"]
        rec["optimizer"] = "reset: fresh %s(lr=%g, module scales %s) at the start of every level" % (
            o["optimizer"], o["lr"], scales or "none")
        sched = o["lr_schedule"]
        cool = (o.get("lr_cooldown_start") or {}).get(level)
        rec["lr_scheduler"] = "none (constant learning rate)" if sched == "constant" else \
            f"{sched} decay of lr over this level's {n_steps} steps (D-021)"
        rec["sanity_before"] = sanity_check(tr, valid, charset)
        print(level, "sanity_before", json.dumps(rec["sanity_before"]), flush=True)
        if best_state is not None:                       # meaningful-training check: previous level's weights
            ev, _ = tr.evaluate(vloader, a.max_decode_tokens, epoch=int(epochs_done))   # same alpha_e as training
            rec["valid_at_transfer"] = {k: ev[k] for k in ("cer_dan", "cer_raw", "wer_dan", "complexity_mean")}
            print(level, "valid_at_transfer", rec["valid_at_transfer"], flush=True)
        eval_every = a.eval_every or c["eval_every"][level]
        freeze = {int(b): until for b, until in (c["encoder_freeze"] or {}).items()}   # deviation
        rec["encoder_freeze"] = freeze or None
        best, log, step, hist, since_best, ext_since = None, [], 0, [], 0, 0
        if a.resume:                                     # same config; data order reseeded (not bit-identical)
            assert len(a.levels) == 1, "--resume supports single-level runs"
            st = torch.load(os.path.join(ckpt_dir, f"{level}_latest.pt"), map_location=dev, weights_only=False)
            tr.model.load_state_dict(st["model"]), tr.optimizer.load_state_dict(st["optimizer"])
            step, tr.step = st["step"], st["global_step"]
            log = [json.loads(ln.split(" ", 1)[1]) for ln in open(a.resume) if ln.startswith(level + " {")]
            log = [e for e in log if e["step"] <= step]
            assert log and log[-1]["step"] == step, "log does not end at the checkpoint step"
            seen, epochs_done, t0 = log[-1]["samples_seen"], log[-1]["epoch"], time.time() - log[-1]["wall_s"]
            for e in log:
                if best is None or e["valid_cer_dan"] <= best["valid_cer_dan"]:
                    best, since_best = e, 0
                else:
                    since_best += 1
            bp = os.path.join(ckpt_dir, f"{level}_best.pt")
            bst = torch.load(bp, map_location="cpu", weights_only=False)
            assert bst["step"] == best["step"], "best checkpoint does not match the log"
            best_state = {"model": bst["model"], "path": os.path.relpath(bp, ROOT)}
            torch.manual_seed(a.seed * 1_000_003 + step)
            rec["resumed"] = {"from_step": step, "global_step": tr.step, "best_step": best["step"],
                              "since_best": since_best, "log": a.resume}
            print(level, "resumed", json.dumps(rec["resumed"]), flush=True)
        while step < n_steps:
            sched_lines = c.get("paragraph_line_schedule") if level == "paragraph" else None
            for batch in loader:
                if sched_lines and train.max_lines is not None:          # recovery: line-count curriculum
                    train.max_lines.value = int([k for s0, k in sched_lines if step >= s0][-1])
                set_dropout_scale(tr.model, curriculum_dropout_scale(seen, o["curriculum_dropout_T"]))
                for b, until in freeze.items():          # block b (1-based) trains from step `until` on
                    for prm in tr.model.encoder.blocks[b - 1].parameters():
                        prm.requires_grad_(step >= until)
                if sched != "constant":
                    for g in tr.optimizer.param_groups:
                        g["lr"] = o["lr"] * g.get("scale", 1.0) * lr_multiplier(sched, step, n_steps, cool)
                r = tr.train_step(batch, epoch=int(epochs_done), alpha_l=c["alpha_l"][LEVELS.index(level)],
                                  micro=(c.get("micro_batch") or {}).get(level))
                hist.append(r)
                seen += len(batch["names"])
                epochs_done += len(batch["names"]) / len(train)
                step += 1
                if save_request["flag"]:
                    save_request["flag"] = False
                    torch.save({"model": tr.model.state_dict(), "optimizer": tr.optimizer.state_dict(), "level": level,
                                "step": step, "global_step": tr.step, "config": cfg},
                               os.path.join(ckpt_dir, f"{level}_latest.pt"))
                    print(level, f"saved latest at step {step} on request", flush=True)
                if step % eval_every == 0 or step == n_steps:
                    ev, _ = tr.evaluate(vloader, a.max_decode_tokens, epoch=int(epochs_done))
                    n_syn, n_all = sum(h["synthetic_in_batch"] for h in hist), sum(h["batch_size"] for h in hist)
                    entry = {"step": step, "epoch": epochs_done, "samples_seen": seen,
                             "synthetic_fraction": n_syn / max(1, n_all), "synthetic": n_syn, "real": n_all - n_syn,
                             "eps_scheduled_sampling": hist[-1]["eps_scheduled_sampling"],
                             "memory_grad_norm": float(np.mean([h["memory_grad_norm"] for h in hist])),
                             "c_target_mean": float(np.mean([h["c_target_mean"] for h in hist])),
                             "train_loss": float(np.mean([h["total"] for h in hist])),
                             "train_text": float(np.mean([h["text"] for h in hist if h["text"] is not None] or [np.nan])),
                             "train_layout": float(np.mean([h["layout"] for h in hist if h["layout"] is not None] or [np.nan])),
                             "complexity_train": float(np.mean([h["complexity_mean"] for h in hist
                                                                if h["complexity_mean"] is not None] or [np.nan])),
                             **{f"valid_{k}": ev[k] for k in ("cer_dan", "cer_raw", "wer_dan", "complexity_mean")},
                             **{f"valid_{k}": ev[k] for k in ("loer_raw", "loer_repaired", "map_cer_raw", "map_cer_repaired",
                                                             "loer_bounded_pairs") if k in ev},
                             "max_lines": (train.max_lines.value if getattr(train, "max_lines", None) is not None else None),
                             "wall_s": time.time() - t0}
                    hist = []
                    log.append(entry)
                    print(level, json.dumps(entry), flush=True)
                    torch.save({"model": tr.model.state_dict(), "optimizer": tr.optimizer.state_dict(), "level": level,
                                "step": step, "global_step": tr.step, "config": cfg},
                               os.path.join(ckpt_dir, f"{level}_latest.pt"))       # resumable at every evaluation
                    if step in a.snapshot_steps:
                        torch.save({"model": tr.model.state_dict(), "level": level, "step": step, "valid": entry,
                                    "config": cfg}, os.path.join(ckpt_dir, f"{level}_step{step}.pt"))
                    if best is None or ev["cer_dan"] <= best["valid_cer_dan"]:
                        best, since_best = entry, 0
                        path = os.path.join(ckpt_dir, f"{level}_best.pt")
                        torch.save({"model": tr.model.state_dict(), "level": level, "step": step, "valid": entry,
                                    "config": cfg}, path)
                        best_state = {"model": copy.deepcopy(tr.model.state_dict()), "path": os.path.relpath(path, ROOT)}
                    else:
                        since_best += 1
                    if since_best >= c["patience_evals"] and (sched != "constant_then_linear" or cool is None):  # cooldown levels run to cap
                        print(level, f"early stop after {since_best} evaluations without improvement", flush=True)
                        n_steps = step
                    if a.extension_patience and step > a.extension_patience[0]:
                        ext_since = 0 if best is entry else ext_since + 1
                        if ext_since >= a.extension_patience[1]:
                            print(level, f"extension early stop: {ext_since} evaluations after "
                                         f"{a.extension_patience[0]} without a new best", flush=True)
                            n_steps = step
                if step >= n_steps:
                    break
        rec.update({"log": log, "best": best, "steps_run": step, "best_checkpoint": best_state["path"],
                    "best_checkpoint_sha256": sha256_file(os.path.join(ROOT, best_state["path"]))})
        # transfer next level from the best of this one (also leaves the model at the best weights)
        tr.model.load_state_dict(best_state["model"])
        rec["valid_after"] = {k: best[k] for k in best if k.startswith("valid_")}
        record["levels"].append(rec)
    record["provenance"] = launch
    out = os.path.join(ROOT, "experiments", "arxiv_v1_reconstruction", "curriculum", f"{a.run_name}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(record, open(out, "w"), indent=1, ensure_ascii=False, default=str)
    print("wrote", out)


if __name__ == "__main__":
    main()
