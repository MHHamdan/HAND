"""D-054: corpus-aware crop rule of the factorised paragraph pipeline (synthetic arrays only; no corpus text)."""
import numpy as np

from hand_paper_v1.analysis.factorized_pipeline import MARGIN_RIGHT, crop, crop_margin


def test_crop_margin_per_corpus():
    assert crop_margin({"data": {}}) == MARGIN_RIGHT == 24                       # READ default (D-030), unchanged
    assert crop_margin({"data": {"dataset": "READ_2016", "line_crop_margin": None}}) == 24
    assert crop_margin({"data": {"dataset": "RIMES_2011", "line_crop_margin": None}}) == 0
    assert crop_margin({"data": {"dataset": "IAM_RWTH", "line_crop_margin": {"right": 8}}}) == 8


def test_crop_uses_margin_and_clips():
    img = np.zeros((50, 100, 3), np.uint8)
    b = {"top": 10, "bottom": 20, "left": 30, "right": 60}
    assert crop(img, b).shape[:2] == (10, 54)                                   # default = READ +24
    assert crop(img, b, 0).shape[:2] == (10, 30)
    assert crop(img, dict(b, right=95), 24).shape[:2] == (10, 70)               # clipped at the image border
