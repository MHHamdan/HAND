"""D-057 KHATT (Arabic): loaders, logical label order, charset, internal dev split, CTC target order, RTL rendering.

Data-dependent tests skip when formatted/ is absent. Test splits are only counted (labels.pkl keys, file count);
no test image or transcription is loaded. Every string written here is made up.
"""
import json
import os
import random

import numpy as np
import pytest
import torch

from hand_paper_v1.config import load_config
from hand_paper_v1.datasets import corpora, khatt
from hand_paper_v1.datasets import read2016 as R
from hand_paper_v1.datasets.synthetic import SyntheticLineGenerator, rtl_pieces
from hand_paper_v1.training.ctc_pretrain import ctc_output_text, ctc_target_text

CONFIG = "configs/arxiv_v1_khatt.yaml"
MADE_UP = ["ذهب سمير إلى السوق، واشترى كتاباً جديداً.", "هل تعلم أن القمر يدور حول الأرض؟ نعم!",
           "لا شيء يبقى: مسؤول، بيئة، قراءة ـ 1"]
# leaves whose VALUE differs from the RIMES config (data.canvas is re-derived for KHATT but equals RIMES [192, 1280])
ALLOWED_DIFF_VS_RIMES = {"data.charset_size", "data.dataset", "data.image_mean", "data.image_std",
                         "data.split_manifest", "pretraining.data", "pretraining.font_manifest"}


def _need():
    for lvl in ("line", "paragraph"):
        folder = os.path.join(corpora.FORMATTED, corpora.CORPORA["KHATT"][lvl])
        if not os.path.exists(os.path.join(folder, "provenance.json")):
            pytest.skip(f"{folder} or its provenance.json absent (git-ignored dataset; python -m hand_paper_v1.datasets.khatt)")


def _cfg():
    return load_config(os.path.join(R.ROOT, CONFIG))[0]


def _manifest(cfg):
    return os.path.join(R.ROOT, cfg["pretraining"]["font_manifest"])


def test_config_changes_only_dataset_leaves():
    _, rimes = load_config(os.path.join(R.ROOT, "configs/arxiv_v1_rimes2011.yaml"))
    _, new = load_config(os.path.join(R.ROOT, CONFIG))
    assert set(rimes) == set(new)
    assert {k for k in rimes if rimes[k]["value"] != new[k]["value"]} == ALLOWED_DIFF_VS_RIMES
    assert new["data.dataset"]["value"] == "KHATT" and new["data.layout_tokens"]["value"] == ""
    assert all(new[k]["provenance"] for k in ALLOWED_DIFF_VS_RIMES)


def test_direction_registry():
    assert corpora.direction_of(_cfg()) == "rtl"
    assert corpora.direction_of(None) == "ltr" == corpora.direction_of(load_config()[0])
    for c in ("configs/arxiv_v1_rimes2011.yaml", "configs/arxiv_v1_iam_rwth.yaml"):
        assert corpora.direction_of(load_config(os.path.join(R.ROOT, c))[0]) == "ltr"


def test_split_counts():
    _need()
    counts = corpora.split_counts("KHATT")                            # keys / files only
    for level, exp in corpora.CORPORA["KHATT"]["expected"].items():
        for split, n in exp.items():
            assert counts[level][split] == {"labels": n, "files": n}, (level, split)


def test_logical_order_helper_on_made_up_text():
    for s in MADE_UP:
        stored = s[::-1]                                              # how the mirror stores a line
        assert khatt.logical(stored) == s
    para = "\n".join(MADE_UP)
    assert khatt.logical("\n".join(l[::-1] for l in MADE_UP)) == para  # per line, line order kept


def test_charset_round_trip_and_size():
    _need()
    cfg = _cfg()
    cs = R.load_charset(cfg)
    assert len(cs) == cfg["data"]["charset_size"] == 59 and cs == sorted(set(cs))
    assert "\n" in cs and " " in cs and not set(cs) & set(R.LAYOUT_BEGIN + R.LAYOUT_END)
    ds = R.READ2016Level("line", "valid", cfg, cs, limit=1)
    for s in MADE_UP + ["\n".join(MADE_UP)]:
        ids = ds.encode(s)
        assert "".join(cs[i] for i in ids) == s                       # order unchanged (logical in, logical out)
    assert R.load_charset() != cs


@pytest.mark.parametrize("level", ["line", "paragraph"])
def test_loader_items_logical_order_and_shapes(level):
    _need()
    import pickle
    cfg = _cfg()
    cs = R.load_charset(cfg)
    folder = corpora.CORPORA["KHATT"][level]
    raw = pickle.load(open(os.path.join(corpora.FORMATTED, folder, "labels.pkl"), "rb"))["ground_truth"]
    for split in ("train", "valid"):
        ds = R.READ2016Level(level, split, cfg, cs)
        assert len(ds) == corpora.CORPORA["KHATT"]["expected"][level][split]
        assert [it["name"] for it in ds.items[:3]] == [f"{split}_{k}.png" for k in range(3)]
        for it in ds.items:                                           # stored reversed per line, served logical
            assert it["text"] == khatt.logical(raw[split][it["name"]])
            assert it["writer"] and it["document"].startswith(it["writer"])
        for i in (0, len(ds) - 1):
            x = ds[i]
            assert x["image"].dtype == torch.float32 and x["image"].shape[0] == 3 and min(x["image"].shape[1:]) > 8
            assert "".join(cs[k] for k in x["ids"]) == x["text"] and x["text"].strip()
            if level == "line":
                assert "\n" not in x["text"]
            else:
                it = ds.items[i]
                assert len(it["lines"]) == x["text"].count("\n") + 1
                assert "\n".join(l["text"] for l in it["lines"]) == x["text"]
                assert all(0 <= l["left"] < l["right"] and 0 <= l["top"] < l["bottom"] for l in it["lines"])
                assert x["line_boxes"] is not None and len(x["line_boxes"]) == len(it["lines"])


def test_logical_order_matches_mirror_logical_transcriptions():
    """The mirror's cp1256 files KHATT/labels/<id>.txt are in logical order; the served text must equal them
    (TRAIN, first 200 lines)."""
    _need()
    import re
    prov = json.load(open(os.path.join(corpora.FORMATTED, "KHATT_line", "provenance.json")))
    for it in corpora.build_items("KHATT", "line", "train")[:200]:
        p = os.path.join(khatt.RAW, "labels", prov[it["name"]]["source_id"] + ".txt")
        if not os.path.exists(p):
            pytest.skip("raw KHATT mirror absent")
        ref = re.sub("( )+", " ", open(p, encoding="cp1256").read().replace("\r", "")).strip(" \n")
        assert it["text"] == ref


def test_writer_disjoint_official_splits():
    _need()
    prov = json.load(open(os.path.join(corpora.FORMATTED, "KHATT_line", "provenance.json")))
    w = {s: {p["writer"] for p in prov.values() if p["split"] == s} for s in ("train", "valid", "test")}
    assert not w["train"] & w["valid"] and not w["train"] & w["test"] and not w["valid"] & w["test"]


def test_line_batch_on_corpus_canvas():
    _need()
    cfg = _cfg()
    cs = R.load_charset(cfg)
    try:
        R.set_canvas(cfg)
        ds = R.READ2016Level("line", "valid", cfg, cs, limit=4)
        b = R.collate([ds[i] for i in range(4)], len(cs))
        assert tuple(b["images"].shape) == (4, 3, 192, 1280)
        assert (b["targets"] < len(cs) + 3).all()
    finally:
        R.set_canvas(load_config()[0])


def test_internal_dev_split_writer_disjoint():
    _need()
    cfg = _cfg()
    cs = R.load_charset(cfg)
    for level in ("line", "paragraph"):
        f = os.path.join(corpora.splits_dir("KHATT"), f"{level}_internal_dev_document_holdout.json")
        if not os.path.exists(f):
            pytest.skip("internal dev split not written (python -m hand_paper_v1.datasets.corpora --dataset KHATT --write)")
        rec = json.load(open(f))
        full = R.READ2016Level(level, "train", cfg, cs)
        dev = R.READ2016Level(level, "dev_document", cfg, cs)
        core = R.READ2016Level(level, "train_core_doc", cfg, cs)
        assert len(dev) == rec["dev_count"] and len(dev) + len(core) == len(full)
        assert not {it["writer"] for it in dev.items} & {it["writer"] for it in core.items}
        assert {it["writer"] for it in dev.items} == set(rec["writers"])
        if level == "paragraph":
            assert len(dev) == round(0.1 * len(full)) == 99


def test_ctc_target_order():
    k, rimes = _cfg(), load_config(os.path.join(R.ROOT, "configs/arxiv_v1_rimes2011.yaml"))[0]
    for s in MADE_UP:
        assert ctc_target_text(s, k) == s[::-1] and ctc_output_text(ctc_target_text(s, k), k) == s
        assert ctc_target_text(s, rimes) == s == ctc_target_text(s, load_config()[0])


def test_rtl_pieces():
    for s in MADE_UP:
        assert "".join(p for p, _ in rtl_pieces(s)) == s
    assert [p for p, _ in rtl_pieces("مسؤول")] == ["مسؤ", "و", "ل"]          # PAW ends after a right-joining letter
    assert [p for p, _ in rtl_pieces("كتاباً")] == ["كتا", "باً"]             # marks stay with their letter
    assert ("12", "ltr") in rtl_pieces("عام 12")


def test_rtl_rendering_deterministic_and_r0_only():
    cfg = _cfg()
    try:
        g = SyntheticLineGenerator(_manifest(cfg), MADE_UP, seed=0)
    except (FileNotFoundError, OSError):
        pytest.skip("frozen Google Fonts snapshot absent")
    outs = []
    for _ in range(2):
        g.rng = random.Random(3)
        outs.append(g.render(MADE_UP[0]))
    assert outs[0].dtype == np.uint8 and outs[0].ndim == 3 and outs[0].shape[2] == 3
    assert np.array_equal(outs[0], outs[1]) and outs[0].min() < 128 < outs[0].max()
    with pytest.raises(NotImplementedError):
        SyntheticLineGenerator(_manifest(cfg), MADE_UP, seed=0, style="R1").render(MADE_UP[0])


def test_rtl_rendering_joins_letters():
    """Shaped (joined) rendering is narrower than the same letters drawn in isolated forms side by side."""
    cfg = _cfg()
    try:
        g = SyntheticLineGenerator(_manifest(cfg), MADE_UP, seed=0)
    except (FileNotFoundError, OSError):
        pytest.skip("frozen Google Fonts snapshot absent")
    word = "بيت"
    for path in g.fonts[:5]:
        font = g._font_raqm(path, 40)
        joined = font.getlength(word, direction="rtl")
        isolated = sum(font.getlength(c, direction="rtl") for c in word)
        assert joined < isolated, path


def test_synthetic_factory_uses_khatt_training_data():
    _need()
    cfg = _cfg()
    try:
        gen = R.synthetic_factory(cfg, seed=0)()
    except (FileNotFoundError, OSError):
        pytest.skip("frozen Google Fonts snapshot absent")
    cs = set(R.load_charset(cfg))
    gen.rng = random.Random(0)
    img, text = gen.sample("line")
    assert img.ndim == 3 and img.shape[2] == 3 and img.dtype == np.uint8 and set(text) <= cs


def test_font_manifest_covers_training_charset():
    cfg = _cfg()
    m = json.load(open(_manifest(cfg)))
    assert m["dataset"] == "KHATT" and m["selected_count"] == len(m["fonts"]) == len(m["eligible"])
    assert all(not f["unsupported"] and not f["empty_glyph"] and f["arab_shaping"] for f in m["fonts"])
    _need()
    train_chars = {c for it in corpora.build_items("KHATT", "line", "train") for c in it["text"]} - {" "}
    assert set(m["printable"]) == train_chars
