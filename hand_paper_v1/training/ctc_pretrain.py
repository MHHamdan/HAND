"""CTC pre-training of the HAND encoder (arXiv v1 Sec. IV-A Eq. 18; App.: "We train a line-level model on
synthetic printed lines using the CTC loss. This model serves as a strong initialization for the encoder").

Model: the reconstructed HANDEncoder (trunk + single-page scale head; MSAP and decoder absent) -> mean over
the valid feature rows -> linear CTC head (charset + blank). Data: READ 2016 training lines and synthetic
printed lines (hand_paper_v1/datasets/synthetic.py) with probability `--p-synthetic`. Validation: greedy
CTC CER on READ 2016 validation lines. Never initialised from the frozen e14/DAN weights.

    CUDA_VISIBLE_DEVICES=0 flock /tmp/sparknet-gpu0.lock python -m hand_paper_v1.training.ctc_pretrain \
        --run-name smoke --steps 2000 --eval-every 500

Output: experiments/arxiv_v1_reconstruction/ctc/<run-name>/{config.json, log.jsonl, best.pt, last.pt,
result.json}; result.json holds the provenance, font-manifest and checkpoint SHA-256 and validation CER.
HAND initialisation: `init_hand_encoder_from_ctc(model, best.pt)` (encoder keys only; decoder random, Alg. 1).
"""
import argparse
import json
import os
import random
import time

import editdistance
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from hand_paper_v1.config import DEFAULT, load_config
from hand_paper_v1.datasets.read2016 import PAD_MULTIPLE, READ2016Level, bucket, line_geometry, load_charset
from hand_paper_v1.datasets.synthetic import SyntheticLineGenerator
from hand_paper_v1.models.encoder import HANDEncoder
from hand_paper_v1.training.curriculum import curriculum_dropout_scale, set_dropout_scale
from hand_paper_v1.training.provenance import ROOT, run_provenance, sha256_file


class HANDCTCLineModel(nn.Module):
    def __init__(self, cfg, num_symbols):
        super().__init__()
        self.encoder = HANDEncoder(cfg)
        self.blank = num_symbols
        self.ctc_head = nn.Linear(cfg["decoder"]["d_model"], num_symbols + 1)

    def forward(self, images, image_hw):
        from contextlib import nullcontext
        from hand_paper_v1.models.padding import valid_region
        with valid_region(image_hw, images.shape[-2:]) if self.encoder.padding_invariant else nullcontext():
            trunk, _ = self.encoder.trunk(images)
            f = self.encoder.head_for("single")(trunk)                          # (B, d, H_f, W_f)
        B, d, H, W = f.shape
        rows = torch.zeros(B, 1, H, 1, device=f.device)
        lengths = []
        for i, (h, w) in enumerate(image_hw):
            hf, wf = HANDEncoder.feature_size(int(h), int(w), self.encoder.trunk_width_reduction, 1)
            rows[i, :, :hf] = 1
            lengths.append(wf)
        f = (f * rows).sum(2) / rows.sum(2)                                      # mean over valid rows
        return self.ctc_head(f.transpose(1, 2)), torch.tensor(lengths)            # (B, W_f, C)


def init_hand_encoder_from_ctc(hand_model, ckpt_path):
    """Alg. 1 l.1: theta_e <- M_line. Loads every encoder tensor of the CTC checkpoint; reports the rest."""
    sd = torch.load(ckpt_path, map_location="cpu")["model"]
    enc = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
    own = hand_model.encoder.state_dict()
    loaded = {k: v for k, v in enc.items() if k in own and own[k].shape == v.shape}
    hand_model.encoder.load_state_dict(loaded, strict=False)
    return {"loaded": len(loaded), "encoder_tensors": len(own),
            "not_loaded": sorted(set(own) - set(loaded)), "ckpt_sha256": sha256_file(ckpt_path)}


def ctc_greedy(logits, lengths, blank):
    out = []
    for seq, n in zip(logits.argmax(-1).tolist(), lengths.tolist()):
        prev, s = None, []
        for t in seq[:n]:
            if t != prev and t != blank:
                s.append(t)
            prev = t
        out.append(s)
    return out


def ctc_target_text(text, cfg):
    """CTC needs a target that is monotone in the frame order (left to right in the image). Labels are kept in
    logical Unicode order; for a right-to-left corpus (KHATT) the CTC target is the label reversed (= the visual
    order the KHATT mirror distributes). Every other corpus: the label unchanged."""
    from hand_paper_v1.datasets.corpora import direction_of
    return text[::-1] if direction_of(cfg) == "rtl" else text


def ctc_output_text(text, cfg):
    """Inverse of ctc_target_text: a greedy CTC string (frame order) -> logical order, before any CER."""
    return ctc_target_text(text, cfg)


def _pad(images):
    from hand_paper_v1.datasets.read2016 import pad_images
    return pad_images(images, "line")                                    # canvas when configured


class _CTCMix(torch.utils.data.Dataset):
    """Endless mixture: synthetic printed line with probability p, else a random READ training line."""

    def __init__(self, train, syn, p, mean, std, length, seed, aug=None):
        self.train, self.syn, self.p, self.mean, self.std, self.length, self.seed = train, syn, p, mean, std, length, seed
        self.aug = aug                    # W3-A: (level, ink_fade, fill, preset) for synthetic lines; None = legacy

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = random.Random(self.seed * 1_000_003 + i)
        if rng.random() < self.p:
            self.syn.rng = rng
            arr, text = self.syn.sample()
            arr = line_geometry(arr, self.train.geometry)
            if self.aug is not None:
                from hand_paper_v1.datasets.augmentation import augment
                arr = augment(arr, *self.aug)
                if arr.shape[2] == 1:
                    arr = np.repeat(arr, 3, axis=2)
            return torch.from_numpy((arr.astype(np.float32) - self.mean) / self.std).permute(2, 0, 1), text
        it = self.train[rng.randrange(len(self.train))]
        return it["image"], it["text"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--steps", type=int, default=None, help="default: config pretraining.max_steps")
    ap.add_argument("--eval-every", type=int, default=None, help="default: config pretraining.eval_every")
    ap.add_argument("--patience", type=int, default=None, help="evaluations without improvement before stopping")
    ap.add_argument("--batch", type=int, default=None, help="default: Eq. 21 B_0 (line level)")
    ap.add_argument("--p-synthetic", type=float, default=None)
    ap.add_argument("--font-manifest", default=None, help="default: config pretraining.font_manifest")
    ap.add_argument("--valid-limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-split", default="train", help="mT5 recovery: oof_A_train / oof_B_train (scan-disjoint TRAIN folds)")
    ap.add_argument("--valid-split", default="valid", help="mT5 recovery: oof_A_dev / oof_B_dev (early stopping, best.pt)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=JSON",
                    help="declared assumption-study override, e.g. encoder.block_channels=[24,48,96,128,128]")
    ap.add_argument("--config", default=DEFAULT, help="D-048: e.g. configs/arxiv_v1_rimes2011.yaml (default READ 2016)")
    a = ap.parse_args()
    random.seed(a.seed), np.random.seed(a.seed), torch.manual_seed(a.seed)
    overrides = {k: json.loads(v) for k, v in (kv.split("=", 1) for kv in a.set)}
    a.config = os.path.abspath(a.config)
    cfg, _ = load_config(a.config, overrides=overrides)
    from hand_paper_v1.datasets.read2016 import set_canvas
    if cfg["pretraining"].get("use_canvas"):                              # CTC stays on legacy padding
        set_canvas(cfg)                                                   # (E2CV failed its rule)
    pt = cfg["pretraining"]
    a.steps = a.steps or pt["max_steps"]
    a.eval_every = a.eval_every or pt["eval_every"]
    a.patience = a.patience or pt["patience_evals"]
    a.p_synthetic = pt["p_synthetic"] if a.p_synthetic is None else a.p_synthetic
    a.font_manifest = a.font_manifest or os.path.join(ROOT, pt["font_manifest"])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    charset = load_charset(cfg)
    train = READ2016Level("line", a.train_split, cfg, charset, augment=bool(pt.get("augment")))   # W3-A (default off)
    valid = READ2016Level("line", a.valid_split, cfg, charset, limit=a.valid_limit)
    syn = SyntheticLineGenerator(a.font_manifest, [it["text"] for it in train.items], ranges=pt["synthetic_ranges"],
                                 seed=a.seed, style=pt["synthetic_renderer"])
    mean, std = np.array(cfg["data"]["image_mean"], np.float32), np.array(cfg["data"]["image_std"], np.float32)
    model = HANDCTCLineModel(cfg, len(charset)).to(dev)
    o = cfg["optimisation"]
    opt = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[o["optimizer"]](
        model.parameters(), lr=o["lr"], weight_decay=o["weight_decay"])
    scaler = torch.amp.GradScaler(enabled=o["amp"] and dev.type == "cuda")
    B = a.batch or cfg["curriculum"]["batch_b0"]
    out_dir = os.path.join(ROOT, "experiments", "arxiv_v1_reconstruction", "ctc", a.run_name)
    os.makedirs(out_dir, exist_ok=True)
    json.dump({"args": vars(a), "overrides": overrides, "batch": B, "synthetic_ranges": syn.r, "synthetic_renderer": syn.style, "font_manifest_sha256": syn.manifest_sha256},
              open(os.path.join(out_dir, "config.json"), "w"), indent=1)
    log = open(os.path.join(out_dir, "log.jsonl"), "w")
    launch = run_provenance(a.config, os.path.join(ROOT, cfg["data"]["split_manifest"]), a.seed)   # at launch
    best, seen, t0, hist, since_best = None, 0, time.time(), [], 0

    def evaluate():
        model.eval()
        edits = chars = 0
        with torch.no_grad():
            for k in range(0, len(valid), 32):
                items = [valid[j] for j in range(k, min(k + 32, len(valid)))]
                x, hw = _pad([it["image"] for it in items])
                logits, lens = model(x.to(dev), hw)
                for p, it in zip(ctc_greedy(logits.float().cpu(), lens, model.blank), items):
                    edits += editdistance.eval(ctc_output_text("".join(charset[i] for i in p), cfg), it["text"])
                    chars += len(it["text"])
        model.train()
        return edits / max(1, chars), edits, chars

    model.train()
    aug = (train.aug_level, train.ink_fade, train.aug_fill, train.aug_preset) if pt.get("augment") else None
    mix = _CTCMix(train, syn, a.p_synthetic, mean, std, a.steps * B, a.seed, aug)
    loader = iter(torch.utils.data.DataLoader(mix, batch_size=B, shuffle=False, num_workers=8,
                                              collate_fn=lambda b: b, persistent_workers=True))
    for step in range(1, a.steps + 1):
        set_dropout_scale(model, curriculum_dropout_scale(seen, o["curriculum_dropout_T"]))
        items = next(loader)
        imgs, texts = [x for x, _ in items], [t for _, t in items]
        x, hw = _pad(imgs)
        targets = [torch.tensor([charset.index(c) for c in ctc_target_text(t, cfg)]) for t in texts]
        with torch.autocast(dev.type, enabled=scaler.is_enabled()):
            logits, lens = model(x.to(dev), hw)
        logp = F.log_softmax(logits.float(), -1).transpose(0, 1)                  # (T, B, C)
        loss = F.ctc_loss(logp, torch.cat(targets).to(dev), lens.to(dev),
                          torch.tensor([len(t) for t in targets]).to(dev), blank=model.blank, zero_infinity=True)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), o["grad_clip"])
        scaler.step(opt)
        scaler.update()
        seen += B
        hist.append(loss.item())
        if step % a.eval_every == 0 or step == a.steps:
            cer, e, n = evaluate()
            rec = {"step": step, "samples": seen, "train_loss_mean": float(np.mean(hist)), "valid_cer": cer,
                   "valid_edits": e, "valid_chars": n, "wall_s": time.time() - t0}
            hist = []
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
            state = {"model": model.state_dict(), "step": step, "valid_cer": cer, "charset": charset}
            torch.save(state, os.path.join(out_dir, "last.pt"))
            if best is None or cer <= best["valid_cer"]:
                best, since_best = rec, 0
                torch.save(state, os.path.join(out_dir, "best.pt"))
            else:
                since_best += 1
            if since_best >= a.patience:
                print(f"early stop: {since_best} evaluations without improvement", flush=True)
                break
    res = {"best": best, "last_step": step, "stopped_early": step < a.steps,
           "best_sha256": sha256_file(os.path.join(out_dir, "best.pt")),
           "font_manifest": os.path.relpath(a.font_manifest, ROOT), "font_manifest_sha256": syn.manifest_sha256,
           "provenance": dict(launch, batch=B, p_synthetic=a.p_synthetic)}
    json.dump(res, open(os.path.join(out_dir, "result.json"), "w"), indent=1)
    print("best", best)


if __name__ == "__main__":
    main()
