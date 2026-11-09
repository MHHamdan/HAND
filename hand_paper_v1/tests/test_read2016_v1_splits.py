"""arXiv:2412.18981v1 Table V split reconstruction (hand_paper_v1/datasets/read2016_v1_splits.py)."""
import json
import os

import pytest

from hand_paper_v1.datasets import read2016_v1_splits as v1

RAW = os.path.join(v1.ROOT, "raw_READ2016")
MANIFEST = os.path.join(v1.ROOT, "experiments", "arxiv_v1_reproduction", "manifests", "READ_2016_v1_splits.json")


@pytest.fixture(scope="module")
def manifest():
    if not os.path.isdir(RAW):
        pytest.skip("raw_READ2016 is git-ignored and absent")
    return v1.build_manifest(v1.load_pages())


def test_every_level_matches_v1_table_v(manifest):
    assert manifest["counts"] == {k: list(c) for k, c in v1.V1_TABLE_V.items()}


def test_triple_rule_drops_unpaired_scans_and_one_final_window(manifest):
    for split in v1.SPLITS:
        unpaired = set(manifest["levels"]["double_page"]["splits"][split]["unpaired_scans"])
        triple = manifest["levels"]["triple_page"]["splits"][split]
        used = [s for t in triple["samples"] for s in t["scans"]]
        assert len(used) == len(set(used)) == 3 * triple["n"]          # non-overlapping
        assert not unpaired & set(used)                                 # unpaired scans never used
        assert set(triple["dropped_scans"]) - unpaired                  # plus the tail the bound drops


def test_consecutive_scan_rule_does_not_match_v1():
    # The consecutive-scan builder (three consecutive scans, remainder dropped) gives 116/16/16, not v1's 112/15/15.
    assert (350 // 3, 50 // 3, 50 // 3) == (116, 16, 16) != v1.V1_TABLE_V["triple_page"]


def test_committed_manifest_is_current(manifest):
    if not os.path.exists(MANIFEST):
        pytest.skip("manifest not built")
    on_disk = json.load(open(MANIFEST))
    assert on_disk["counts"] == manifest["counts"]
    assert on_disk["levels"]["triple_page"] == manifest["levels"]["triple_page"]
    assert on_disk["levels"]["double_page"] == manifest["levels"]["double_page"]
