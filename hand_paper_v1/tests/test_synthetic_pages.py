"""Unit tests for the synthetic localiser pages (hand_paper_v1/localizer/synthetic_pages.py).

    python -m pytest hand_paper_v1/tests/test_synthetic_pages.py -q
"""
import random

import numpy as np
import pytest

from hand_paper_v1.localizer import train as T
from hand_paper_v1.localizer.model import OUT_STRIDE, core_target, separation_target, set_geometry
from hand_paper_v1.localizer.synthetic_pages import SyntheticPages, ink_layer, paper_of


@pytest.fixture(scope="module")
def gen():
    set_geometry(core_frac=0.35, in_scale=1.0)          # M1_sep4 geometry
    return SyntheticPages(max_pages=12, verbose=False)


@pytest.fixture(scope="module")
def samples(gen):
    rng = random.Random(123)
    return [gen.sample(rng) for _ in range(25)]


def test_bank_is_page_train_only(gen):
    from hand_paper_v1.localizer.pages import page_items
    dev = {it["name"] for it in page_items("page_dev")}
    train = page_items("page_train")
    assert not dev & {it["name"] for it in train}
    assert sum(len(v) for v in gen.lines.values()) > 100 and len(gen.bg) == 12
    for v in gen.lines.values():
        for lay in v[:50]:
            assert lay.dtype == np.uint8 and lay.ndim == 2


def test_ink_layer_keeps_own_band_and_drops_margin_blobs():
    grey = np.full((60, 100), 220, np.uint8)
    grey[25:35, 10:90] = 40          # own stroke through the central band
    grey[0:6, 40:50] = 40            # neighbour descender at the top edge of the box
    paper = paper_of(grey)
    lay = ink_layer(grey, paper, {"top": 0, "bottom": 60, "left": 0, "right": 100})
    assert lay.shape == (60, 100) and lay.min() >= 0 and lay.max() <= 1
    assert lay[30, 50] < 0.5         # own ink kept
    assert lay[2, 45] == 1.0         # neighbour blob removed


def test_shapes_and_boxes_inside_page(samples):
    for it in samples:
        W, H = it["image"].size
        assert it["image"].mode == "L"
        assert 1 <= len(it["lines"]) <= 80
        for l in it["lines"]:
            assert 0 <= l["left"] < l["right"] <= W and 0 <= l["top"] < l["bottom"] <= H
            assert l["bottom"] - l["top"] >= 8 and l["right"] - l["left"] >= 8
            assert l["mode"] in ("body", "annotation", "page_number")


def test_layout_variety(samples):
    modes = {l["mode"] for it in samples for l in it["lines"]}
    assert modes == {"body", "annotation", "page_number"}
    ratios = []                                       # tight pitch: some body boxes overlap their neighbour
    for it in samples:
        b = sorted([l for l in it["lines"] if l["mode"] == "body"], key=lambda l: l["top"])
        ratios += [x["bottom"] - y["top"] for x, y in zip(b, b[1:])]
    assert max(ratios) > 0 and min(ratios) < 0


def test_ink_inside_boxes(samples):
    """Every box contains ink darker than the page's paper; the masks (core targets) cover only box rows/cols."""
    for it in samples[:10]:
        x = np.asarray(it["image"], np.float32)
        paper = np.median(x)
        for l in it["lines"]:
            crop = x[l["top"]:l["bottom"], l["left"]:l["right"]]
            assert crop.min() < paper - 30
        m = core_target(it["lines"], x.shape[0], x.shape[1])
        inbox = np.zeros_like(m, bool)
        s = 1.0 / OUT_STRIDE
        for l in it["lines"]:
            inbox[int(l["top"] * s):int(np.ceil(l["bottom"] * s)), int(l["left"] * s):int(np.ceil(l["right"] * s))] = True
        assert m.sum() > 0 and not (m.astype(bool) & ~inbox).any()


def test_trainer_targets_consistent(samples):
    T.TRAIN_OPTS.update(sep=True, degrade=False)
    rng = random.Random(0)
    xs, ms, ss = zip(*[T.augment(it, rng) for it in samples[:4]])
    for x, m, sp in zip(xs, ms, ss):
        h, w = int(np.ceil(x.shape[0] / OUT_STRIDE)), int(np.ceil(x.shape[1] / OUT_STRIDE))
        assert abs(m.shape[0] - h) <= 1 and abs(m.shape[1] - w) <= 1 and m.shape == sp.shape
        assert set(np.unique(m)) <= {0.0, 1.0}
        assert not ((sp > 0) & (m > 0)).any()          # corridors are background only
    X, M, V, S = T.batchify(xs, ms, ss)
    assert X.shape[0] == 4 and X.shape[1] == 1 and M.shape[-2:] == V.shape[-2:] == S.shape[-2:]
    assert X.shape[-1] == 4 * M.shape[-1] and X.shape[-2] == 4 * M.shape[-2]
    assert float(S.sum()) > 0                        # close neighbours produce M1 corridors


def test_separation_target_cross_region(samples):
    for it in samples:
        W, H = it["image"].size
        S = separation_target(it["lines"], H, W)
        assert S.min() >= 0 and S.max() <= 2.0


def test_deterministic(gen):
    a, b = gen.sample(random.Random(7)), gen.sample(random.Random(7))
    assert a["lines"] == b["lines"]
    assert (np.asarray(a["image"]) == np.asarray(b["image"])).all()
