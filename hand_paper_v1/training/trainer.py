"""One HAND training step and evaluation on a READ 2016 level (Alg. 1 inner loop).

step:
  1. decoder inputs: 20 % uniform token corruption (A); scheduled sampling with eps(step) from a
     no-grad teacher-forced pass (B)
  2. forward (encoder -> C(x) -> gate -> first pass -> MSAP decoder)
  3. Eq. 32 loss, x alpha_l (Eq. 19 / Alg. 1 l.19), backward, clip, step
"""
import torch

from hand_paper_v1.datasets.read2016 import LAYOUT_BEGIN, LAYOUT_END
from hand_paper_v1.inference.decoder import greedy_decode

LAYOUT_SET = set(LAYOUT_BEGIN + LAYOUT_END)
from hand_paper_v1.metrics.text import text_metrics
from hand_paper_v1.models.hand import HANDModel
from hand_paper_v1.training.losses import HANDLoss, measured_complexity
from hand_paper_v1.training.teacher_forcing import corrupt_inputs, mix_predictions, sampling_probability


class HANDTrainer:
    def __init__(self, cfg, charset, device, model=None):
        self.cfg, self.charset, self.device = cfg, charset, device
        self.num_symbols = len(charset)
        self.model = (model or HANDModel(cfg, self.num_symbols)).to(device)
        layout_ids = [charset.index(c) for c in LAYOUT_BEGIN + LAYOUT_END if c in charset]   # none in RIMES/IAM
        self.loss = HANDLoss(cfg, layout_ids, self.model.decoder.pad)
        o = cfg["optimisation"]
        opt = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[o["optimizer"]]
        self.optimizer = opt(self.model.parameters(), lr=o["lr"], weight_decay=o["weight_decay"])
        self.step = 0
        self.measured_ref = None
        self.amp = bool(o["amp"]) and device.type == "cuda"     # bf16 autocast: no loss scaling needed
        self.two_pass = bool(cfg["decoder"].get("two_pass"))   # paragraph recovery (models/two_pass.py)
        if "\n" in charset:
            self.model.decoder.newline_id = charset.index("\n")

    def c_target(self, batch):
        lc = self.cfg["loss"]
        if lc["c_target"] == "level_prior":
            v = [lc["c_target_level_prior"][batch["level"]]] * len(batch["stats"])
        else:
            v = [measured_complexity(s["regions"], s["lines"], s["chars"], s["pages"], self.measured_ref)
                 for s in batch["stats"]]
        return torch.tensor(v, device=self.device)

    def train_step(self, batch, epoch, alpha_l=1.0, use_scheduled_sampling=True, micro=None):
        """One optimizer step on `batch`. micro (compute only): process the already-padded batch in chunks of
        `micro` samples and accumulate gradients, each chunk's loss weighted by its share of the samples. Padding,
        per-sample InstanceNorm and the loss terms (per-sequence CE mean, complexity MSE mean, Eq. 35 element mean
        over equally padded chunks) are unchanged, so the gradient equals the full-batch one up to dropout draws
        and float summation order (exact whenever every sample carries text, as in READ)."""
        tf = self.cfg["teacher_forcing"]
        m, dev = self.model, self.device
        m.train()
        images_all = batch["images"].to(dev)
        tokens_all, targets_all = batch["tokens_in"].to(dev), batch["targets"].to(dev)
        pad = m.decoder.pad
        eps = 0.0
        if tf["scheduled_sampling"] and use_scheduled_sampling:
            eps = sampling_probability(self.step, tf["scheduled_sampling_schedule"], tf["scheduled_sampling_k"],
                                       tf["scheduled_sampling_max"])
        need_gp = self.cfg["msap"]["enabled"] and self.cfg["loss"]["lambda_reg"] > 0 and \
            self.step % self.cfg["loss"]["grad_penalty_every"][batch["level"]] == 0
        B = images_all.shape[0]
        k = B if not micro or micro >= B else int(micro)
        c_tgt_all = self.c_target(batch)
        self.optimizer.zero_grad(set_to_none=True)
        agg, cs = {}, []
        for i0 in range(0, B, k):
            sl = slice(i0, min(B, i0 + k))
            w = (sl.stop - sl.start) / B
            images = images_all[sl].detach() if k < B else images_all
            hw = batch["image_hw"][sl]
            if self.two_pass and batch["level"] != "line":
                from hand_paper_v1.models.two_pass import batch_from_texts
                tb = batch_from_texts(batch["texts"][sl], self.charset, m.decoder.sot, m.decoder.eot, pad, dev)
                tb["tokens_in"] = corrupt_inputs(tb["tokens_in"], tf["token_corruption_p"], self.num_symbols, pad)
                images.requires_grad_(need_gp)
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=self.amp):
                    logits, c = m.forward_two_pass(images, hw, tb, batch["level"], epoch)
                out = self.loss(logits.float(), tb["targets"], None if c is None else c.float(), c_tgt_all[sl],
                                images if need_gp else None)
                (alpha_l * w * out["total"]).backward()
                for key, v in out.items():
                    if v is not None:
                        agg[key] = agg.get(key, 0.0) + w * (v.item() if torch.is_tensor(v) else v)
                    else:
                        agg.setdefault(key, None)
                if c is not None:
                    cs.append(c.detach())
                del logits, out
                continue
            x_in = corrupt_inputs(tokens_all[sl], tf["token_corruption_p"], self.num_symbols, pad)
            tgt_chunk, fr_starts = targets_all[sl], None
            frt = tf.get("freerun_transition")
            if frt and batch["level"] == "paragraph":         # recovery: free-running-prefix transition training
                from hand_paper_v1.training.freerun_transition import build_example, generate_until_newlines, pick_transition
                from hand_paper_v1.inference.decoder import _caps
                texts = batch["texts"][sl]
                nl_id = self.charset.index("\n")
                cand = [j for j in range(len(texts)) if j % 2 == 1 and texts[j].count("\n") >= 1]
                if cand:
                    rs = [pick_transition(texts[j].count("\n") + 1) for j in cand]
                    caps = _caps(m, [hw[j] for j in cand], batch["level"], self.cfg["inference"]["max_tokens"])
                    gens = generate_until_newlines(m, images[cand], [hw[j] for j in cand], batch["level"], rs,
                                                   max(caps), nl_id)
                    rows_in, rows_tg, fr_starts = [], [], [None] * len(texts)
                    clean_in = tokens_all[sl]
                    for j in range(len(texts)):
                        rows_in.append(x_in[j].tolist()); rows_tg.append(tgt_chunk[j].tolist())
                    for j, g in zip(cand, gens):
                        ex = build_example(g, texts[j], self.charset, m.decoder.sot, m.decoder.eot, pad, nl_id)
                        if ex is None:
                            continue
                        ti, tg, n_pre = ex
                        ti_t = torch.tensor(ti, device=dev)
                        cont = ti_t[n_pre + 1:]                   # corrupt continuation inputs only
                        ti_t[n_pre + 1:] = corrupt_inputs(cont[None], tf["token_corruption_p"], self.num_symbols, pad)[0]
                        rows_in[j] = ti_t.tolist()
                        rows_tg[j] = [pad] * n_pre + tg[n_pre:]   # no loss on the generated prefix
                        fr_starts[j] = n_pre
                    T = max(len(r) for r in rows_in)
                    x_in = torch.full((len(texts), T), pad, dtype=torch.long, device=dev)
                    tgt_chunk = torch.full((len(texts), T), pad, dtype=torch.long, device=dev)
                    for j in range(len(texts)):
                        x_in[j, :len(rows_in[j])] = torch.tensor(rows_in[j], device=dev)
                        tgt_chunk[j, :len(rows_tg[j])] = torch.tensor(rows_tg[j], device=dev)
            lam_box = float(self.cfg["loss"].get("lambda_box") or 0)
            boxes = batch.get("line_boxes")
            boxes = boxes[sl] if boxes is not None else None
            use_box = lam_box > 0 and batch["level"] == "paragraph" and boxes is not None and any(boxes)
            if eps > 1e-3:
                with torch.no_grad():
                    pred = m(images, hw, x_in, batch["level"], epoch)[0].argmax(-1)
                x_in = mix_predictions(x_in, pred, eps, pad)
            images.requires_grad_(need_gp)
            final_attn = m.decoder.layers[-1].cross.attn
            if use_box:
                for a_ in final_attn:
                    a_.keep_attn = []
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=self.amp):
                logits, c = m(images, hw, x_in, batch["level"], epoch)
            gp_sep = need_gp and bool(self.cfg["loss"].get("gp_separate_pass"))
            out = self.loss(logits.float(), tgt_chunk, None if c is None else c.float(), c_tgt_all[sl],
                            images if (need_gp and not gp_sep) else None)
            if fr_starts is not None and any(s_ is not None for s_ in fr_starts):
                from hand_paper_v1.training.freerun_transition import transition_loss
                lt = transition_loss(logits.float(), tgt_chunk, fr_starts)
                out["total"] = out["total"] + float(frt.get("lambda", 1.0)) * lt
                out["transition_loss"] = lt.detach()
            if use_box:
                from hand_paper_v1.training.box_supervision import box_loss, line_masks, token_lines
                maps = [t for a_ in final_attn for t in a_.keep_attn]
                for a_ in final_attn:
                    a_.keep_attn = None
                attn = torch.stack(maps).float().mean(0)       # mean over fusion levels
                masks = line_masks(boxes, hw, images.shape[-2:], m.encoder.trunk_width_reduction)
                tl = token_lines(targets_all[sl], self.charset.index("\n"), m.decoder.eot, pad, self.num_symbols)
                lb, nb, mass = box_loss(attn, masks, tl)
                out["total"] = out["total"] + lam_box * lb
                out["box_loss"], out["box_mass"] = lb.detach(), mass
            (alpha_l * w * out["total"]).backward()
            if gp_sep:                                         # Eq. 35 penalty in its own pass, after the main graph is freed
                del logits
                img_gp = images.detach().requires_grad_(True)
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=self.amp):
                    c_gp = m.complexity_only(img_gp, hw, batch["level"])
                g, = torch.autograd.grad(c_gp.float().sum(), img_gp, create_graph=True)
                gp = g.abs().mean()
                (alpha_l * w * self.cfg["loss"]["lambda_c"] * self.cfg["loss"]["lambda_reg"] * gp).backward()
                out["grad_penalty"] = gp.detach()
                del img_gp, c_gp, g, gp
                logits = None
            for key, v in out.items():
                if v is not None:
                    agg[key] = agg.get(key, 0.0) + w * (v.item() if torch.is_tensor(v) else v)
                else:
                    agg.setdefault(key, None)
            if c is not None:
                cs.append(c.detach())
            del logits, out
        mem_sq = sum(float(p.grad.float().pow(2).sum()) for n, p in m.named_parameters()
                     if n.endswith("memory.memory") and p.grad is not None)
        torch.nn.utils.clip_grad_norm_(m.parameters(), self.cfg["optimisation"]["grad_clip"])
        self.optimizer.step()
        self.step += 1
        res = dict(agg)
        res["eps_scheduled_sampling"] = eps
        res["memory_grad_norm"] = mem_sq ** 0.5
        res["synthetic_in_batch"] = sum(1 for n in batch["names"] if str(n).startswith("synthetic_"))
        res["batch_size"] = len(batch["names"])
        res["micro_batch"] = k
        res["c_target_mean"] = float(c_tgt_all.mean())
        res["complexity_mean"] = torch.cat(cs).mean().item() if cs else None
        return res

    def evaluate(self, loader, max_tokens=None, epoch=10 ** 9):
        """Greedy decoding of `loader`; CER/WER (Eq. 37) and, when the references carry layout tokens, LOER and
        mAP_CER (Eq. 39-40, A-44: DAN-repaired and raw). `epoch` sets Eq. 26's alpha_e exactly as in training
; the default 10**9 is the converged value 0.15 for stand-alone evaluation."""
        preds, gts, cs, scores = [], [], [], []
        for batch in loader:
            if self.two_pass and batch["level"] != "line":
                from hand_paper_v1.inference.decoder import _caps
                from hand_paper_v1.models.two_pass import two_pass_decode
                caps = _caps(self.model, batch["image_hw"], batch["level"], max_tokens or self.cfg["inference"]["max_tokens"])
                ids = two_pass_decode(self.model, batch["images"].to(self.device), batch["image_hw"], batch["level"], caps,
                                      epoch=epoch)
                preds += ["".join(self.charset[i] for i in seq) for seq in ids]
                scores += [None] * len(ids)
                gts += batch["texts"]
                continue
            ids, c, sc = greedy_decode(self.model, batch["images"].to(self.device), batch["image_hw"], batch["level"],
                                       max_tokens or self.cfg["inference"]["max_tokens"], epoch=epoch, return_scores=True)
            preds += ["".join(self.charset[i] for i in seq) for seq in ids]
            scores += sc
            gts += batch["texts"]
            if c is not None:
                cs += c.tolist()
        res = text_metrics(preds, gts)
        res["exact_layout_stream_match"] = sum(p == g for p, g in zip(preds, gts)) / max(1, len(gts))
        res["complexity_mean"] = sum(cs) / len(cs) if cs else None
        if any(LAYOUT_SET & set(g) for g in gts):
            from hand_paper_v1.metrics.layout import layout_metrics
            res.update(layout_metrics(preds, gts, scores))
        return res, preds
