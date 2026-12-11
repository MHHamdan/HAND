"""Architecture, geometry and gradient tests for the arXiv v1 reconstruction (CPU, small inputs)."""
import copy
import math

import pytest
import torch

from hand_paper_v1.config import ABLATIONS, TAGS, load_config
from hand_paper_v1.models.encoder import HANDEncoder
from hand_paper_v1.models.hand import HANDModel
from hand_paper_v1.models.hierarchical_fusion import HANDCombinedCrossAttention
from hand_paper_v1.models.positional_encoding import HANDPositionalEncoding2D
from hand_paper_v1.models.sparse_attention import sparse_mask
from hand_paper_v1.training.curriculum import batch_size, transfer
from hand_paper_v1.training.losses import HANDLoss
from hand_paper_v1.training.teacher_forcing import corrupt_inputs, sampling_probability

N_SYM = 99
SIZES = {"line": (40, 300), "paragraph": (96, 200), "single_page": (160, 128), "double_page": (160, 256),
         "triple_page": (160, 384)}


@pytest.fixture(scope="module")
def cfg():
    return load_config()[0]


def _model(cfg, **ov):
    c = copy.deepcopy(cfg)
    for k, v in ov.items():
        node = c
        *ps, last = k.split(".")
        for p in ps:
            node = node[p]
        node[last] = v
    torch.manual_seed(0)
    return HANDModel(c, N_SYM)


def _batch(level, b=1, t=12):
    h, w = SIZES[level]
    torch.manual_seed(1)
    return torch.randn(b, 3, h, w), [(h, w)] * b, torch.randint(0, N_SYM, (b, t))


# ------------------------------------------------------------------ config
def test_every_config_leaf_is_tagged():
    _, prov = load_config()
    assert prov and all(v["provenance"] in TAGS and v["reason"] for v in prov.values())
    assert prov["decoder.num_layers"]["provenance"] == "PAPER" and prov["decoder.num_layers"]["value"] == 6
    assert prov["decoder.d_model"]["provenance"] == "ASSUMPTION"
    assert prov["attention.sparse_mask_semantics"]["provenance"] == "PAPER_EQUATION_CORRECTED_FOR_INTENDED_SEMANTICS"


def test_untagged_value_is_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("decoder:\n  d_model: 256\n")
    with pytest.raises(ValueError):
        load_config(str(p))


# ------------------------------------------------------------------ encoder
def test_encoder_paper_structure(cfg):
    e = _model(cfg).encoder
    assert len(e.blocks) == 5
    assert e.blocks[0].fcn_in[0].kernel_size == (7, 7)
    assert all(b.fcn_in[0].kernel_size == (3, 3) for b in e.blocks[1:])
    for b in e.blocks:
        assert b.down[0].stride[0] == 2                      # five height halvings -> H/32
        assert isinstance(b.fcn_in[1], torch.nn.InstanceNorm2d) and isinstance(b.fcn_in[2], torch.nn.ReLU)
    assert {k: (h.conv[0].out_channels, h.extra_width_stride) for k, h in e.heads.items()} == \
        {"scale_single": (64, 1), "scale_double": (128, 2), "scale_triple": (256, 4)}


@pytest.mark.parametrize("level", list(SIZES))
def test_geometry_per_level(cfg, level):
    m = _model(cfg).eval()
    x, hw, _ = _batch(level)
    levels, key_pad, c, _ = m.encode(x, hw, level)
    h, w = SIZES[level]
    div = {"line": 8, "paragraph": 8, "single_page": 8, "double_page": 16, "triple_page": 32}[level]
    expect = math.ceil(h / 32) * math.ceil(w / div)
    assert all(l.shape == (1, expect, cfg["decoder"]["d_model"]) for l in levels)
    assert not key_pad.any() and 0.0 <= c.item() <= 1.0


def test_feature_size_matches_odd_shapes(cfg):
    m = _model(cfg).eval()
    for h, w in [(33, 97), (161, 255), (65, 130)]:
        x = torch.randn(1, 3, h, w)
        trunk, _ = m.encoder.trunk(x)
        assert tuple(trunk.shape[-2:]) == HANDEncoder.feature_size(h, w, 8, 1)


def test_padding_mask_marks_padded_positions(cfg):
    m = _model(cfg).eval()
    x = torch.randn(2, 3, 64, 256)
    levels, key_pad, _, _ = m.encode(x, [(64, 256), (64, 128)], "line")
    assert key_pad[0].sum() == 0 and key_pad[1].sum() == 2 * 16


def test_every_encoder_component_is_in_the_forward_graph(cfg):
    m = _model(cfg).eval()
    fired = set()
    for i, b in enumerate(m.encoder.blocks):
        for name in ("gated_dsconv", "octave", "se", "gated_conv", "residual", "fcn_out"):
            getattr(b, name).register_forward_hook(lambda *_, n=f"{i}.{name}": fired.add(n))
    x, hw, _ = _batch("single_page")
    m.encode(x, hw, "single_page")
    assert len(fired) == 5 * 6


def test_pe2d_x_in_first_half_y_in_second():
    pe = HANDPositionalEncoding2D(16)(3, 5, "cpu")
    assert torch.allclose(pe[:8, 0, :], pe[:8, 2, :]) and not torch.allclose(pe[:8, :, 0], pe[:8, :, 3])
    assert torch.allclose(pe[8:, :, 0], pe[8:, :, 4]) and not torch.allclose(pe[8:, 0, :], pe[8:, 2, :])


# ------------------------------------------------------------------ decoder / attention
def test_decoder_has_six_layers_and_is_causal(cfg):
    m = _model(cfg).eval()
    assert len(m.decoder.layers) == 6
    x, hw, t = _batch("line")
    with torch.no_grad():
        a, _ = m(x, hw, t, "line")
        t2 = t.clone()
        t2[0, 8:] = (t2[0, 8:] + 1) % N_SYM
        b, _ = m(x, hw, t2, "line")
    assert torch.allclose(a[0, :8], b[0, :8], atol=1e-5) and not torch.allclose(a[0, 8:], b[0, 8:])


def test_cross_attention_uses_encoder_features(cfg):
    m = _model(cfg).eval()
    x, hw, t = _batch("line")
    with torch.no_grad():
        a, _ = m(x, hw, t, "line")
        b, _ = m(x + 1.0, hw, t, "line")
    assert not torch.allclose(a, b)


def test_eq12_literal_multiplication_masks_nothing_and_corrected_mask_does():
    logits = torch.randn(1, 1, 1, 10)
    w = torch.zeros(1, 1, 1, 10)
    w[..., :3] = 1
    literal = torch.softmax(logits * w, -1)
    assert (literal[..., 3:] > 0.05).all()                      # excluded keys keep weight
    allowed = sparse_mask(logits, torch.zeros(1, 10, dtype=torch.bool), "local", 1, 4)
    corrected = torch.softmax(logits.masked_fill(~allowed, float("-inf")), -1)
    assert (corrected[~allowed.expand_as(corrected)] == 0).all()


def test_sparse_pattern_changes_output():
    torch.manual_seed(0)
    q, kv = torch.randn(1, 5, 32), torch.randn(1, 200, 32)
    pad, om = torch.zeros(1, 200, dtype=torch.bool), torch.ones(1)
    a = HANDCombinedCrossAttention(32, 4, 8, {"pattern": "local", "window": 2, "stride": 16}, use_memory=False).eval()
    b = copy.deepcopy(a)
    b.sparse.window = 1000
    assert not torch.allclose(a(q, kv, pad, om), b(q, kv, pad, om))       # the mask restricts the graph
    c = copy.deepcopy(a)
    c.sparse.pattern = "local_strided"
    assert not torch.allclose(a(q, kv, pad, om), c(q, kv, pad, om))       # the two patterns differ


def test_memory_changes_output_and_combination_is_half_half(cfg):
    torch.manual_seed(0)
    q, kv = torch.randn(1, 5, 32), torch.randn(1, 50, 32)
    pad, om = torch.zeros(1, 50, dtype=torch.bool), torch.ones(1)
    a = HANDCombinedCrossAttention(32, 4, 8, {"pattern": "local", "window": 4, "stride": 16}).eval()
    assert a.lambdas == (0.5, 0.5)
    out = a(q, kv, pad, om)
    with torch.no_grad():
        a.memory.memory.add_(1.0)
    assert not torch.allclose(out, a(q, kv, pad, om))


def test_fusion_contributes(cfg):
    m = _model(cfg).eval()
    x, hw, t = _batch("line")
    with torch.no_grad():
        a, _ = m(x, hw, t, "line")
        m.decoder.layers[0].cross.level_weights[0] = 0.0
        b, _ = m(x, hw, t, "line")
    assert m.num_levels == 3 and not torch.allclose(a, b)


# ------------------------------------------------------------------ gradients
def test_gradients_reach_every_paper_component(cfg):
    m = _model(cfg, **{"decoder.share_cross_kv": False}).train()   # per-layer parameter names
    x, hw, t = _batch("single_page", t=10)
    logits, c = m(x, hw, t, "single_page", epoch=10)
    (logits.logsumexp(-1).mean() + (c - 0.5).pow(2).mean()).backward()
    must = {
        "gated encoder": [f"encoder.blocks.{i}.gated_dsconv.w_global.weight" for i in range(5)]
                         + [f"encoder.blocks.{i}.gated_conv.gate.weight" for i in range(5)],
        "octave": [f"encoder.blocks.{i}.octave.low.weight" for i in range(5)],
        "SE": [f"encoder.blocks.{i}.se.se.fc2.bias" for i in range(5)] + [f"encoder.blocks.{i}.se.se.fc1.weight" for i in range(5)],
        "lambda_mem/lambda_sparse": [f"decoder.layers.{i}.cross.attn.0.lambda_params" for i in range(6)],
        "residual": [f"encoder.blocks.{i}.residual.weight" for i in range(5)],
        "scale head": ["encoder.heads.scale_single.conv.0.weight", "encoder.heads.scale_single.project.weight"],
        "memory": [f"decoder.layers.{i}.cross.attn.0.memory.memory" for i in range(6)],
        "sparse branch": [f"decoder.layers.{i}.cross.attn.0.v_proj.weight" for i in range(6)],
        "fusion": [f"decoder.layers.{i}.cross.level_weights" for i in range(6)]
                  + ["encoder.fusion_project.3.weight", "encoder.fusion_project.4.weight"],
        "complexity": ["msap.estimator.w1.weight", "msap.estimator.reduce.weight", "msap.gate.w_g.weight",
                       "msap.alpha.theta", "msap.beta.delta", "msap.omega.gamma", "msap.doc_context.weight"],
        "decoder": [f"decoder.layers.{i}.self_attn.in_proj_weight" for i in range(6)] + ["decoder.output.weight"],
    }
    params = dict(m.named_parameters())
    for group, names in must.items():
        for n in names:
            g = params[n].grad
            assert g is not None and g.abs().sum() > 0, (group, n)


def test_sparse_branch_alone_gets_gradient(cfg):
    m = _model(cfg, **{"attention.use_memory": False}).train()
    x, hw, t = _batch("line")
    m(x, hw, t, "line")[0].sum().backward()
    assert m.decoder.layers[0].cross.attn[0].q_proj.weight.grad.abs().sum() > 0


def test_complexity_input_gradient_for_eq35_penalty(cfg):
    m = _model(cfg).train()
    x, hw, _ = _batch("line")
    x.requires_grad_(True)
    _, _, c, _ = m.encode(x, hw, "line")
    g, = torch.autograd.grad(c.sum(), x, create_graph=True)
    g.abs().mean().backward()
    assert m.msap.estimator.w1.weight.grad.abs().sum() > 0


# ------------------------------------------------------------------ MSAP
def test_complexity_network_is_shared_across_levels_and_small(cfg):
    m = _model(cfg)
    n = sum(p.numel() for p in m.msap.estimator.parameters())
    assert n < 0.05 * 5_600_000
    lit = _model(cfg, **{"msap.complexity.mode": "B"})
    assert sum(p.numel() for p in lit.msap.estimator.parameters()) > 10_000_000   # literal Eq. 43 W1


def test_first_pass_alpha_schedule(cfg):
    m = _model(cfg)
    assert m.msap.alpha_e(0) == pytest.approx(0.1) and m.msap.alpha_e(75) == pytest.approx(0.125)
    assert m.msap.alpha_e(150) == pytest.approx(0.15) and m.msap.alpha_e(10 ** 6) == pytest.approx(0.15)


@pytest.mark.parametrize("ablation", list(ABLATIONS))
def test_ablation_switches_build_and_run(cfg, ablation):
    m = _model(cfg, **ABLATIONS[ablation]).eval()
    x, hw, t = _batch("line")
    logits, c = m(x, hw, t, "line")
    assert logits.shape == (1, t.shape[1], N_SYM + 1)
    full = sum(p.numel() for p in _model(cfg).parameters())
    if ablation in ("no_synthetic", "no_augmentation"):                           # data-only switches
        assert sum(p.numel() for p in m.parameters()) == full
    elif ablation == "disable_sparse_attn":       # mask only; the 6 learned (lambda_mem, lambda_sparse) pairs go with it
        assert full - sum(p.numel() for p in m.parameters()) == 6 * 2
    else:
        assert sum(p.numel() for p in m.parameters()) < full
    if ablation == "disable_msap":
        assert c is None and not hasattr(m.msap, "estimator")


# ------------------------------------------------------------------ training pieces
def test_loss_splits_layout_and_text(cfg):
    layout = [90, 91]
    loss = HANDLoss(cfg, layout, pad_id=101)
    logits = torch.randn(2, 4, 100, requires_grad=True)
    tg = torch.tensor([[1, 90, 2, 99], [91, 3, 99, 101]])
    out = loss(logits, tg, torch.tensor([0.2, 0.8], requires_grad=True), torch.tensor([0.0, 0.5]))
    assert out["layout"] is not None and out["text"] is not None and "complexity_mse" in out
    out["total"].backward()


def test_corruption_keeps_sot_and_pad_and_rate():
    g = torch.Generator().manual_seed(0)
    t = torch.full((200, 50), 5)
    t[:, 0], t[:, 40:] = 100, 101
    c = corrupt_inputs(t, 0.2, 99, 101, g)
    assert (c[:, 0] == 100).all() and (c[:, 40:] == 101).all()
    changed = (c[:, 1:40] != t[:, 1:40]).float().mean().item()
    assert abs(changed - 0.2 * 98 / 99) < 0.02
    assert (t[:, 1:40] == 5).all()                       # input tensor untouched


def test_scheduled_sampling_grows():
    for s in ("linear", "inverse_sigmoid"):
        v = [sampling_probability(x, s, 50000, 0.5) for x in (0, 10 ** 5, 10 ** 6, 10 ** 7)]
        assert v == sorted(v) and v[0] < 0.01 and v[-1] == pytest.approx(0.5, abs=1e-3)


def test_eq21_batch_sizes():
    assert [batch_size(l, 16, 0.5, 1) for l in ("line", "paragraph", "single_page", "double_page", "triple_page")] \
        == [16, 8, 4, 2, 1]


def test_transfer_between_levels_loads_everything(cfg):
    a, b = _model(cfg), _model(cfg)
    rep = transfer(b, a.state_dict())
    assert not rep["missing"] and not rep["unexpected"] and not rep["shape_changed"]


@pytest.mark.parametrize("src", [[2, 3, 4, 5], "octave"])
def test_fusion_source_candidates(cfg, src):
    m = _model(cfg, **{"fusion.source_blocks": src}).train()
    x, hw, t = _batch("double_page")
    logits, _ = m(x, hw, t, "double_page")
    logits.sum().backward()
    assert m.num_levels == (3 if src == "octave" else 4)
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in m.encoder.fusion_project.parameters())


def test_incremental_decoding_equals_full_forward(cfg):
    m = _model(cfg).eval()
    x, hw, t = _batch("paragraph", b=2, t=9)
    with torch.no_grad():
        levels, key_pad, _, state = m.encode(x, hw, "paragraph")
        full = m.decoder(t, levels, key_pad, state)
        cache, steps = [], []
        for i in range(t.shape[1]):
            steps.append(m.decoder.step(t[:, i:i + 1], cache, levels, key_pad, state))
    assert torch.allclose(torch.stack(steps, 1), full, atol=1e-4)


def test_greedy_decode_matches_argmax_of_full_forward(cfg):
    from hand_paper_v1.inference.decoder import greedy_decode
    m = _model(cfg).eval()
    x, hw, _ = _batch("line")
    ids, _ = greedy_decode(m, x, hw, "line", max_tokens=12)
    seq = torch.tensor([[m.decoder.sot] + ids[0]])
    with torch.no_grad():
        levels, key_pad, _, state = m.encode(x, hw, "line", 10 ** 9)
        full = m.decoder(seq, levels, key_pad, state).argmax(-1)[0]
    assert full[:len(ids[0])].tolist() == ids[0]
    assert all(a.kv_memo is None for a in m.modules() if hasattr(a, "kv_memo"))


def test_shared_cross_kv_ties_projections_and_decodes_incrementally(cfg):
    base = sum(p.numel() for p in _model(cfg, **{"decoder.share_cross_kv": False}).parameters())
    m = _model(cfg, **{"decoder.share_cross_kv": True}).eval()
    L = m.decoder.layers
    for layer in L[1:]:
        assert layer.cross.attn[0].k_proj is L[0].cross.attn[0].k_proj
        assert layer.cross.attn[0].v_proj is L[0].cross.attn[0].v_proj
        assert layer.cross.attn[0].q_proj is not L[0].cross.attn[0].q_proj
    d = cfg["decoder"]["d_model"]
    assert base - sum(p.numel() for p in m.parameters()) == 5 * 2 * (d * d + d)
    x, hw, t = _batch("paragraph", b=2, t=9)
    with torch.no_grad():
        levels, key_pad, _, state = m.encode(x, hw, "paragraph")
        full = m.decoder(t, levels, key_pad, state)
        cache, steps = [], []
        for i in range(t.shape[1]):
            steps.append(m.decoder.step(t[:, i:i + 1], cache, levels, key_pad, state))
    assert torch.allclose(torch.stack(steps, 1), full, atol=1e-4)


def test_padding_invariant_encoder_matches_unpadded_forward(cfg):
    from hand_paper_v1.inference.decoder import greedy_decode
    m = _model(cfg, **{"encoder.padding_invariant": True}).eval()
    x, hw, _ = _batch("line")
    H, W = hw[0]
    outs = []
    for extra_h, extra_w in ((0, 0), (32, 128), (64, 512)):
        xp = torch.zeros(1, 3, H + extra_h, W + extra_w)
        xp[..., :H, :W] = x[..., :H, :W]
        with torch.no_grad():
            levels, key_pad, _, _ = m.encode(xp, [(H, W)], "line")
            ids, _ = greedy_decode(m, xp, [(H, W)], "line", max_tokens=8)
        outs.append((levels[-1][0][~key_pad[0]], ids))
    for f, ids in outs[1:]:
        assert float((f - outs[0][0]).norm() / outs[0][0].norm()) < 1e-3 and ids == outs[0][1]


# ------------------------------------------------------------------ paper-fidelity leaves
def test_d039_defaults_are_the_paper_reading(cfg):
    _, prov = load_config()
    assert cfg["decoder"]["share_cross_kv"] is False and prov["decoder.share_cross_kv"]["provenance"] == "PAPER"
    assert cfg["attention"]["lambda_learnable"] is True
    assert cfg["encoder"]["se_merge_mode"] == "concat" and cfg["encoder"]["residual_position"] == "gated_conv"


def test_d039_cross_kv_not_shared_and_lambdas_learnable(cfg):
    m = _model(cfg)
    a0, a1 = m.decoder.layers[0].cross.attn[0], m.decoder.layers[1].cross.attn[0]
    assert a0.k_proj is not a1.k_proj and a0.v_proj is not a1.v_proj           # Eq. 10-11 per layer
    assert a0.lambda_params is not None and a0.lambda_params.requires_grad
    assert torch.allclose(a0.lambda_params, torch.tensor([0.5, 0.5]))        # Alg. 3 "Initialize"
    legacy = _model(cfg, **{"decoder.share_cross_kv": True, "attention.lambda_learnable": False})
    l0, l1 = legacy.decoder.layers[0].cross.attn[0], legacy.decoder.layers[1].cross.attn[0]
    assert l0.k_proj is l1.k_proj and l0.lambda_params is None and l0.lambdas == (0.5, 0.5)


def test_d039_se_merge_concat_has_no_merge_conv(cfg):
    for b in _model(cfg).encoder.blocks:
        assert b.se.merge_mode == "concat" and not hasattr(b.se, "merge")
        assert b.se.se.fc1.in_features == b.octave.c_high + b.octave.c_low
    legacy = _model(cfg, **{"encoder.se_merge_mode": "concat_conv"})
    assert all(hasattr(b.se, "merge") for b in legacy.encoder.blocks)


def test_d039_residual_position_changes_graph_not_params(cfg):
    a = _model(cfg)
    b = _model(cfg, **{"encoder.residual_position": "block_output"})
    assert sum(p.numel() for p in a.parameters()) == sum(p.numel() for p in b.parameters())
    x, hw, _ = _batch("line")
    a.eval(), b.eval()
    with torch.no_grad():
        ta, _ = a.encoder.trunk(x)
        tb, _ = b.encoder.trunk(x)
    assert ta.shape == tb.shape and not torch.allclose(ta, tb)


def test_parameter_count_within_ten_percent_of_table_iv(cfg):
    m = _model(cfg)
    rows = m.parameter_budget()                                               # asserts its own consistency
    n = rows["TOTAL"]
    assert n == sum(p.numel() for p in {id(p): p for p in m.parameters()}.values())
    assert abs(n / 5.60e6 - 1) <= 0.10, n
    assert rows["other"] == 0
    legacy = _model(cfg, **{"decoder.share_cross_kv": True})
    assert legacy.parameter_budget()["TOTAL"] < n                            # shared K/V counted once


def test_layout_metrics_perfect_and_broken_predictions():
    from hand_paper_v1.metrics.layout import layout_metrics
    gt = "ⓟⓝ12Ⓝⓢⓑhello worldⒷⓐnoteⒶⓈⓅ"
    perfect = layout_metrics([gt], [gt], [[1.0] * len(gt)])
    assert perfect["loer_raw"] == 0 and perfect["map_cer_raw"] == 1.0
    assert perfect["loer_repaired"] == 0 and perfect["layout_repair_ops"] == 0
    broken = layout_metrics(["ⓟⓝ12Ⓝⓢⓑhello worldⒷ"], [gt], None)           # unpaired section/page tokens
    assert broken["loer_raw"] > 0 and broken["map_cer_raw"] < 1.0
    assert broken["layout_repair_ops"] > 0
