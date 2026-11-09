"""
READ 2016 split reconstruction for arXiv:2412.18981v1 Table V.

v1 Table V:  line 8,367/1,043/1,140 · paragraph 1,602/182/199 · single page 350/50/50 ·
             double page 169/24/24 · triple page 112/15/15 · vocabulary 89.

The first four are DAN's constructions (arXiv:2203.12273) and come out of the unchanged DAN-derived
formatter `hand/Datasets/dataset_formatters/read2016_formatter.py`:
  line       one sample per PAGE-XML TextLine (formatter's `format_read2016_line` order)
  paragraph  one sample per TextRegion
  page       one sample per scan
  double     scans grouped by their *written* page number (`group_by_page_number`); groups of size != 2
             are dropped

The triple level is not DAN's and v1 gives only its counts and one sentence ("we systematically combined
consecutive pages ... The reduction in sample count (112 training, 15 validation, 15 test) reflects
natural document boundaries and unpaired pages"). No v1-era builder survives. Of 64 candidate rules
(page pool x order x chunking x scan-gap handling) exactly one family gives
112/15/15:

  pool      the scans that belong to a DAN double-page pair (unpaired scans dropped)
  order     scan order (identical membership to DAN's group order)
  chunking  non-overlapping windows of 3, starting indices `range(0, n - 3, 3)`

The `range(0, n - 3, 3)` bound drops the final complete window when n is a multiple of 3 (valid and
test: 48 paired scans -> 15, not 16). Status: RECONSTRUCTED_WITH_EVIDENCE (unique count match plus the
"unpaired pages" sentence); the membership itself cannot be verified against a v1 artefact.

Builds a manifest only (scan ids, region/line indices, PAGE-XML sha256); writes no images.

    python -m hand_paper_v1.datasets.read2016_v1_splits \
        --out experiments/arxiv_v1_reproduction/manifests/READ_2016_v1_splits.json
"""
import argparse
import hashlib
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from hand.Datasets.dataset_formatters.read2016_formatter import READ2016DatasetFormatter  # noqa: E402
from hand_v2.data.format_read_dan_splits import make_temp_tree  # noqa: E402

SPLITS = ("train", "valid", "test")
V1_TABLE_V = {
    "line": (8367, 1043, 1140),
    "paragraph": (1602, 182, 199),
    "single_page": (350, 50, 50),
    "double_page": (169, 24, 24),
    "triple_page": (112, 15, 15),
}
V1_VOCAB_SIZE = 89


class _RawView(READ2016DatasetFormatter):
    """DAN's READ 2016 parser over a symlink view of raw_READ2016; never writes or deletes."""

    def __init__(self, temp_fold):
        super().__init__("double_page", sem_token=True, end_token=True)
        self.temp_fold = temp_fold


def _scan_number(scan):
    return int(re.findall(r"\d+", scan)[0])


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_pages(temp_fold=None):
    """Per split, the scans in the formatter's order with written page number, side and regions."""
    temp_fold = temp_fold or os.path.join(ROOT, "formatted", "_read_raw_view")
    make_temp_tree(temp_fold)
    fmt = _RawView(temp_fold)
    raw = fmt.preformat_read2016()
    number_tokens = (fmt.tokens["number"], fmt.tokens["number"].upper())
    pages = {}
    for split in SPLITS:
        rows = []
        for p in raw[split]:
            # The sorted regions are used only for the written page number and side (DAN's rule);
            # line and paragraph order follow the unsorted XML order, as DAN's line/paragraph levels do.
            _, sorted_regions, _, side = fmt.sort_text_regions([dict(r) for r in p["text_regions"]], p["width"])
            label = sorted_regions[0]["label"].replace(".", "").replace(" ", "")
            for t in number_tokens:
                label = label.replace(t, "")
            scan = os.path.basename(os.path.realpath(p["img_path"]))
            xml = os.path.join(os.path.dirname(os.path.realpath(p["img_path"])), "page", scan.rsplit(".", 1)[0] + ".xml")
            if not os.path.exists(xml):
                xml = os.path.join(temp_fold, split, "page", scan.rsplit(".", 1)[0] + ".xml")
            rows.append({"scan": scan, "written_page": int(label), "side": side,
                         "xml_sha256": _sha256(os.path.realpath(xml)),
                         "n_lines_per_region": [len(r["lines"]) for r in p["text_regions"]]})
        pages[split] = rows
    return pages


def dan_pairs(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["written_page"], []).append(r)
    return [g for g in groups.values() if len(g) == 2]


def v1_triples(rows):
    paired = sorted((r for g in dan_pairs(rows) for r in g), key=lambda r: _scan_number(r["scan"]))
    return [paired[i:i + 3] for i in range(0, len(paired) - 3, 3)]


def build_manifest(pages):
    m = {"source": "raw_READ2016 (ICFHR 2016 PublicData/Training, PublicData/Validation, Test-ICFHR-2016)",
         "parser": "hand/Datasets/dataset_formatters/read2016_formatter.py:preformat_read2016 (DAN-derived)",
         "v1_table_v": {k: list(v) for k, v in V1_TABLE_V.items()}, "levels": {}}
    lv = m["levels"]
    lv["line"] = {"rule": "one sample per TextLine, XML order", "status": "RECONSTRUCTED_WITH_EVIDENCE", "splits": {}}
    lv["paragraph"] = {"rule": "one sample per TextRegion, XML order", "status": "RECONSTRUCTED_WITH_EVIDENCE", "splits": {}}
    lv["single_page"] = {"rule": "one sample per scan", "status": "RECONSTRUCTED_WITH_EVIDENCE", "splits": {}}
    lv["double_page"] = {"rule": "DAN group_by_page_number; groups of size != 2 dropped",
                         "status": "RECONSTRUCTED_WITH_EVIDENCE", "splits": {}}
    lv["triple_page"] = {"rule": "DAN-paired scans in scan order; windows of 3 at range(0, n-3, 3)",
                         "status": "RECONSTRUCTED_WITH_EVIDENCE (count match only; membership unverifiable)",
                         "splits": {}}
    for split in SPLITS:
        rows = pages[split]
        lines = [{"name": f"{split}_{i}", "scan": scan, "region": ri, "line": li}
                 for i, (scan, ri, li) in enumerate((r["scan"], ri, li) for r in rows
                                                    for ri, n in enumerate(r["n_lines_per_region"]) for li in range(n))]
        regions = [{"name": f"{split}_{i}", "scan": r["scan"], "region": ri}
                   for i, (r, ri) in enumerate((r, ri) for r in rows for ri in range(len(r["n_lines_per_region"])))]
        lv["line"]["splits"][split] = {"n": len(lines), "samples": lines}
        lv["paragraph"]["splits"][split] = {"n": len(regions), "samples": regions}
        lv["single_page"]["splits"][split] = {"n": len(rows), "samples": [
            {"scan": r["scan"], "written_page": r["written_page"], "side": r["side"], "xml_sha256": r["xml_sha256"]}
            for r in rows]}
        pairs = dan_pairs(rows)
        lv["double_page"]["splits"][split] = {"n": len(pairs), "samples": [
            {"name": f"{split}_{i}", "scans": [r["scan"] for r in g], "written_page": g[0]["written_page"]}
            for i, g in enumerate(pairs)]}
        unpaired = sorted({r["scan"] for r in rows} - {r["scan"] for g in pairs for r in g}, key=_scan_number)
        lv["double_page"]["splits"][split]["unpaired_scans"] = unpaired
        triples = v1_triples(rows)
        used = {r["scan"] for t in triples for r in t}
        lv["triple_page"]["splits"][split] = {"n": len(triples), "samples": [
            {"name": f"{split}_{i}", "scans": [r["scan"] for r in t], "written_pages": [r["written_page"] for r in t]}
            for i, t in enumerate(triples)],
            "dropped_scans": sorted({r["scan"] for r in rows} - used, key=_scan_number)}
    m["counts"] = {k: [v["splits"][s]["n"] for s in SPLITS] for k, v in lv.items()}
    m["matches_v1_table_v"] = {k: m["counts"][k] == list(V1_TABLE_V[k]) for k in V1_TABLE_V}
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "experiments", "arxiv_v1_reproduction", "manifests",
                                                   "READ_2016_v1_splits.json"))
    a = ap.parse_args()
    m = build_manifest(load_pages())
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(m, f, indent=1, ensure_ascii=False)
    for k, v in m["counts"].items():
        print(f"{k:12s} {v}  v1 {list(V1_TABLE_V[k])}  {'MATCH' if m['matches_v1_table_v'][k] else 'DIFFERS'}")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
