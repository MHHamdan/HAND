"""D-048 corpus dimension: RIMES 2011 and IAM (RWTH split) loaders, charsets, internal dev splits, configs.

Data-dependent tests skip when formatted/ is absent. Test splits are only counted (labels.pkl keys, file count);
no test image or transcription is loaded. Strings used for round-trips are made up.
"""
import json
import os
import random

import numpy as np
import pytest
import torch

from hand_paper_v1.config import load_config
from hand_paper_v1.datasets import corpora
from hand_paper_v1.datasets import read2016 as R

CONFIGS = {"RIMES_2011": "configs/arxiv_v1_rimes2011.yaml", "IAM_RWTH": "configs/arxiv_v1_iam_rwth.yaml"}
MADE_UP = {"RIMES_2011": ["Zébulon reçoit 12 cœurs où ça ?", "À l'été, Éloise dîne : 3,50 € (n° 7)"],
           "IAM_RWTH": ["Quixotic zebras jump over 42 #lazy dogs!", "\"Yes\" (or no) - it's 7:30; done & dusted."]}
ALLOWED_DIFF = {"curriculum.levels", "data.canvas", "data.charset_size", "data.dataset", "data.image_mean",
                "data.image_std", "data.layout_tokens", "data.line_crop_margin", "data.split_manifest",
                "pretraining.data"}


def _need(dataset):
    for lvl in ("line", "paragraph"):
        if not os.path.exists(os.path.join(corpora.FORMATTED, corpora.CORPORA[dataset][lvl], "labels.pkl")):
            pytest.skip(f"formatted/{corpora.CORPORA[dataset][lvl]} absent (git-ignored dataset)")


def _cfg(dataset):
    cfg, _ = load_config(os.path.join(R.ROOT, CONFIGS[dataset]))
    return cfg


@pytest.mark.parametrize("dataset", sorted(CONFIGS))
def test_config_changes_only_dataset_leaves(dataset):
    _, read = load_config()
    _, new = load_config(os.path.join(R.ROOT, CONFIGS[dataset]))
    assert set(read) == set(new)                                      # every leaf present and tagged
    assert {k for k in read if read[k]["value"] != new[k]["value"]} == ALLOWED_DIFF
    assert new["data.dataset"]["value"] == dataset
    assert new["data.layout_tokens"]["value"] == ""


def test_default_dataset_is_read():
    cfg, _ = load_config()
    assert corpora.dataset_of(cfg) == "READ_2016" == corpora.dataset_of(None)


@pytest.mark.parametrize("dataset", sorted(CONFIGS))
def test_split_counts_match_audit(dataset):
    _need(dataset)
    counts = corpora.split_counts(dataset)                            # keys / files only
    for level, exp in corpora.CORPORA[dataset]["expected"].items():
        for split, n in exp.items():
            assert counts[level][split] == {"labels": n, "files": n}, (level, split)


@pytest.mark.parametrize("dataset", sorted(CONFIGS))
def test_charset_round_trip_and_size(dataset):
    _need(dataset)
    cfg = _cfg(dataset)
    cs = R.load_charset(cfg)
    assert len(cs) == cfg["data"]["charset_size"] and cs == sorted(set(cs))
    assert "\n" in cs and " " in cs and not set(cs) & set(R.LAYOUT_BEGIN + R.LAYOUT_END)
    ds = R.READ2016Level("line", "valid", cfg, cs, limit=1)
    for s in MADE_UP[dataset] + ["\n".join(MADE_UP[dataset])]:
        assert "".join(cs[i] for i in ds.encode(s)) == s
    assert R.load_charset() != cs                                     # READ default untouched


@pytest.mark.parametrize("dataset", sorted(CONFIGS))
@pytest.mark.parametrize("level", ["line", "paragraph"])
def test_loader_items_and_shapes(dataset, level):
    _need(dataset)
    cfg = _cfg(dataset)
    cs = R.load_charset(cfg)
    for split in ("train", "valid"):
        ds = R.READ2016Level(level, split, cfg, cs)
        assert len(ds) == corpora.CORPORA[dataset]["expected"][level][split]
        assert [it["name"] for it in ds.items[:3]] == [f"{split}_{k}.png" for k in range(3)]
        for i in (0, len(ds) - 1):
            x = ds[i]
            assert x["image"].dtype == torch.float32 and x["image"].shape[0] == 3 and min(x["image"].shape[1:]) > 8
            assert torch.isfinite(x["image"]).all()
            assert "".join(cs[k] for k in x["ids"]) == x["text"] and x["text"].strip()
            if level == "line":
                assert "\n" not in x["text"]
            else:
                it = ds.items[i]
                assert it["lines"] and len(it["lines"]) == x["text"].count("\n") + 1
                assert "\n".join(l["text"] for l in it["lines"]) == x["text"]
                assert all(0 <= l["left"] < l["right"] and 0 <= l["top"] < l["bottom"] for l in it["lines"])
                assert x["line_boxes"] is not None and len(x["line_boxes"]) == len(it["lines"])
                assert all(0.0 <= v <= 1.0 for b in x["line_boxes"] for v in b)


@pytest.mark.parametrize("dataset", sorted(CONFIGS))
def test_line_batch_on_corpus_canvas(dataset):
    _need(dataset)
    cfg = _cfg(dataset)
    cs = R.load_charset(cfg)
    try:
        R.set_canvas(cfg)
        ds = R.READ2016Level("line", "valid", cfg, cs, limit=4)
        b = R.collate([ds[i] for i in range(4)], len(cs))
        H, W = cfg["data"]["canvas"]["line"]
        assert tuple(b["images"].shape) == (4, 3, H, W)
        assert all(h <= H and w <= W for h, w in b["image_hw"])     # no validation line is downscaled
        assert (b["targets"] < len(cs) + 3).all()
    finally:
        R.set_canvas(load_config()[0])


@pytest.mark.parametrize("dataset", sorted(CONFIGS))
def test_internal_dev_split_is_document_disjoint_train_subset(dataset):
    _need(dataset)
    cfg = _cfg(dataset)
    cs = R.load_charset(cfg)
    for level in ("line", "paragraph"):
        f = os.path.join(corpora.splits_dir(dataset), f"{level}_internal_dev_document_holdout.json")
        if not os.path.exists(f):
            pytest.skip("internal dev split not written (python -m hand_paper_v1.datasets.corpora --write)")
        rec = json.load(open(f))
        full = R.READ2016Level(level, "train", cfg, cs)
        dev = R.READ2016Level(level, "dev_document", cfg, cs)
        core = R.READ2016Level(level, "train_core_doc", cfg, cs)
        assert len(dev) == rec["dev_count"] and len(dev) + len(core) == len(full)
        assert all(it["name"].startswith("train_") for it in dev.items)
        dd, cd = {it["document"] for it in dev.items}, {it["document"] for it in core.items}
        assert dd and not dd & cd
        if dataset == "IAM_RWTH":
            assert not {it["writer"] for it in dev.items} & {it["writer"] for it in core.items}
        if level == "paragraph":
            assert len(dev) == {"RIMES_2011": 100, "IAM_RWTH": 50}[dataset]
        valid_docs = {it["document"] for it in R.READ2016Level(level, "valid", cfg, cs).items}
        assert not valid_docs & (dd | cd)                             # train and valid scans are distinct


def test_loss_without_layout_tokens():
    from hand_paper_v1.training.losses import HANDLoss
    cfg, _ = load_config()
    loss = HANDLoss(cfg, [], pad_id=12)
    assert loss.layout_ids.dtype == torch.long and loss.layout_ids.numel() == 0
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(2, 5, 11, generator=g, requires_grad=True)
    targets = torch.tensor([[1, 2, 3, 10, 12], [4, 5, 10, 12, 12]])
    out = loss(logits, targets, None, torch.zeros(2))
    total = out["total"] if isinstance(out, dict) else out[0]
    assert torch.isfinite(total)
    total.backward()


@pytest.mark.parametrize("dataset", sorted(CONFIGS))
def test_synthetic_factory_uses_corpus_training_data(dataset):
    _need(dataset)
    cfg = _cfg(dataset)
    try:
        gen = R.synthetic_factory(cfg, seed=0)()
    except (FileNotFoundError, OSError):
        pytest.skip("frozen Google Fonts snapshot absent")
    cs = set(R.load_charset(cfg))
    gen.rng = random.Random(0)
    for level in ("line", "paragraph"):
        img, text = gen.sample(level)
        assert img.ndim == 3 and img.shape[2] == 3 and img.dtype == np.uint8
        assert set(text) <= cs
