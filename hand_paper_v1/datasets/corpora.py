"""Corpus dimension of the arXiv v1 reconstruction: READ 2016 (default, unchanged), RIMES 2011,
IAM on the RWTH/Aachen split. Selected by the config leaf `data.dataset`.

  READ_2016 every level as before (hand_paper_v1/datasets/read2016.py; v1 Table V splits)
  RIMES_2011 line formatted/RIMES_line 10,530 / 801 / 778 (DAN/VAN split; 2 training lines missing)
              paragraph formatted/RIMES_paragraph 1,400 / 100 / 100 (text + one box per line)
  IAM_RWTH line formatted/IAM_line_aachen 6,482 / 976 / 2,915 (RWTH split, writer-disjoint)
              paragraph formatted/IAM_page_aachen 747 / 116 / 336 (handwritten block; boxes in pages ->
                                                                           paragraphs -> lines, flattened here)
  KHATT line formatted/KHATT_line 4,672 / 963 / 999 (official KHATT v1.0 lists, writer-disjoint;
                                                                           39 test ids lack an image locally)
              paragraph formatted/KHATT_paragraph 986 / 220 / 213 (line images stacked by the formatter; boxes
                                                                           re-derived, datasets/khatt.py)
KHATT labels are stored reversed (visual order) in the formatted sets; `build_items` returns them in logical Unicode
order (`khatt.logical`, line by line), the order the decoder emits and CER is computed on. `direction` "rtl" marks the
corpus for the CTC stage (targets in left-to-right image order, see training/ctc_pretrain.ctc_target_text).
All formatted sets are 150 dpi (300 dpi halved, as DAN). Charset = the paragraph-level labels.pkl charset (line charset
plus "\\n"); no layout tokens. Image mean / std: pixel-weighted over the paragraph-level TRAINING images, the method that
reproduces the READ 2016 config values from READ_2016_page_sem_dan/train exactly.

    python -m hand_paper_v1.datasets.corpora --dataset RIMES_2011 --write # split manifest, internal dev split,
                                                                             # mean / std, font coverage
Test splits: only counted (labels.pkl keys and file count); never decoded or displayed here.
"""
import argparse
import json
import os
import pickle
import random

import numpy as np

from hand_paper_v1.training.provenance import ROOT, sha256_file

FORMATTED = os.path.join(ROOT, "formatted")
DEFAULT_DATASET = "READ_2016"
CORPORA = {
    "RIMES_2011": {"line": "RIMES_line", "paragraph": "RIMES_paragraph", "charset_from": "RIMES_paragraph",
                   "expected": {"line": {"train": 10530, "valid": 801, "test": 778},
                                "paragraph": {"train": 1400, "valid": 100, "test": 100}}},
    "IAM_RWTH": {"line": "IAM_line_aachen", "paragraph": "IAM_page_aachen", "charset_from": "IAM_page_aachen",
                 "expected": {"line": {"train": 6482, "valid": 976, "test": 2915},
                              "paragraph": {"train": 747, "valid": 116, "test": 336}}},
    "KHATT": {"line": "KHATT_line", "paragraph": "KHATT_paragraph", "charset_from": "KHATT_paragraph",
              "direction": "rtl", "label_order": "reversed_per_line",
              "expected": {"line": {"train": 4672, "valid": 963, "test": 999},
                           "paragraph": {"train": 986, "valid": 220, "test": 213}}},
}
SPLITS = ("train", "valid", "test")


def dataset_of(cfg):
    return (cfg or {}).get("data", {}).get("dataset", DEFAULT_DATASET) if cfg else DEFAULT_DATASET


def direction_of(cfg):
    """Writing direction of the run's corpus: "rtl" for KHATT, "ltr" for every other corpus (READ default)."""
    d = dataset_of(cfg)
    return CORPORA[d].get("direction", "ltr") if d in CORPORA else "ltr"


def splits_dir(dataset):
    return os.path.join(ROOT, "data", dataset, "splits")


def _labels(folder):
    return pickle.load(open(os.path.join(FORMATTED, folder, "labels.pkl"), "rb"))


def _index(name):
    return int(name.split("_")[1].split(".")[0])


def corpus_charset(dataset):
    c = CORPORA[dataset]
    cs = sorted(_labels(c["charset_from"])["charset"])
    line = set(_labels(c["line"])["charset"])
    assert line <= set(cs), f"{dataset}: line charset not contained in {c['charset_from']}"
    return cs


def flat_lines(gt):
    """Line boxes of a paragraph-level label in reading order: RIMES `lines`, IAM pages -> paragraphs -> lines."""
    if "lines" in gt:
        src = gt["lines"]
    elif "pages" in gt:
        src = [ln for pg in gt["pages"] for par in pg["paragraphs"] for ln in par["lines"]]
    else:
        return None
    return [{"text": l["text"], "top": int(l["top"]), "bottom": int(l["bottom"]), "left": int(l["left"]),
             "right": int(l["right"])} for l in src]


def build_items(dataset, level, split):
    """Items of one formatted split, ordered by sample index: name, image path, text, line boxes (paragraph level),
    document (scan) id and writer id where the formatter recorded them."""
    if level not in ("line", "paragraph"):
        raise ValueError(f"{dataset} has no {level} level")
    folder = CORPORA[dataset][level]
    gt = _labels(folder)["ground_truth"][split]
    prov = json.load(open(os.path.join(FORMATTED, folder, "provenance.json")))
    if CORPORA[dataset].get("label_order") == "reversed_per_line":                     # KHATT
        return _items_reversed(dataset, level, split, folder, gt, prov)
    items = []
    for n in sorted(gt, key=_index):
        p = prov.get(n, {})
        it = {"name": n, "image": os.path.join(FORMATTED, folder, split, n), "text": gt[n]["text"],
              "document": p.get("document"), "writer": p.get("writer")}
        if level == "paragraph":
            it["lines"] = flat_lines(gt[n])
        items.append(it)
    return items


def _items_reversed(dataset, level, split, folder, gt, prov):
    """Labels are plain strings stored line-reversed; text returned in logical order. Paragraph line boxes come
    from the provenance sidecar (TRAIN / VALID; hand_paper_v1/datasets/khatt.py), test paragraphs carry none."""
    from hand_paper_v1.datasets.khatt import derive_split_boxes, logical
    derived = None
    if level == "paragraph" and split == "test":       # final test opening only (marker-guarded inside)
        derived, report = derive_split_boxes("test")
        print("KHATT test box derivation:", report, flush=True)
    items = []
    for n in sorted(gt, key=_index):
        p = prov[n]
        text = logical(gt[n])
        it = {"name": n, "image": os.path.join(FORMATTED, folder, split, n), "text": text,
              "document": p["document"], "writer": p["writer"]}
        if level == "paragraph":
            boxes = p.get("line_boxes") if derived is None else derived[n]
            it["lines"] = None if boxes is None else [dict(b, text=t) for b, t in zip(boxes, text.split("\n"))]
            if it["lines"] is not None:
                assert len(it["lines"]) == text.count("\n") + 1, n
        items.append(it)
    return items


def split_counts(dataset):
    """Counts only (labels.pkl keys and image files); test content is not read."""
    out = {}
    for level in ("line", "paragraph"):
        folder = CORPORA[dataset][level]
        gt = _labels(folder)["ground_truth"]
        out[level] = {s: {"labels": len(gt[s]), "files": len(os.listdir(os.path.join(FORMATTED, folder, s)))}
                      for s in SPLITS}
    return out


def train_mean_std(dataset):
    """Pixel-weighted channel mean / std of the paragraph-level training images (RGB, 0-255)."""
    from multiprocessing import Pool
    folder = os.path.join(FORMATTED, CORPORA[dataset]["paragraph"], "train")
    files = sorted(os.path.join(folder, f) for f in os.listdir(folder))
    with Pool(16) as pool:
        r = pool.map(_px_stats, files, chunksize=8)
    s, s2, n = sum(x[0] for x in r), sum(x[1] for x in r), sum(x[2] for x in r)
    mean = s / n
    return mean.tolist(), np.sqrt(s2 / n - mean ** 2).tolist(), len(files)


def _px_stats(path):
    from PIL import Image
    a = np.asarray(Image.open(path).convert("RGB"), np.float64).reshape(-1, 3)
    return a.sum(0), (a ** 2).sum(0), a.shape[0]


# ---- internal development split (scan / writer-disjoint subset of TRAIN; valid and test untouched) ----

def internal_dev_documents(dataset):
    """RIMES_2011: the last 100 training paragraphs (train2011-1300.. -1399), the same construction DAN/VAN used to
    cut the official validation split from the RIMES 2011 training list; one paragraph per letter scan, so the split is
    scan-disjoint (RIMES carries no writer ids locally: writer-disjointness cannot be verified).
    IAM_RWTH: writers (training forms) in random.Random(0) order of the sorted writer ids, each added whole while the
    total stays <= 50 forms, until exactly 50 or the list is exhausted; writer-disjoint from the rest of TRAIN.
    KHATT: the same whole-writer rule with the target round(0.1 x 986) = 99 TRAIN paragraphs."""
    items = build_items(dataset, "paragraph", "train")
    if dataset == "RIMES_2011":
        docs = [it["document"] for it in items[-100:]]
        return docs, {"rule": "last 100 training paragraphs (DAN/VAN validation construction); scan-disjoint",
                      "writers": None}
    if dataset == "IAM_RWTH":
        by_writer = {}
        for it in items:
            by_writer.setdefault(it["writer"], []).append(it["document"])
        writers = sorted(by_writer)
        random.Random(0).shuffle(writers)
        chosen, total = [], 0
        for w in writers:
            if total + len(by_writer[w]) <= 50:
                chosen.append(w)
                total += len(by_writer[w])
            if total == 50:
                break
        docs = [it["document"] for it in items if it["writer"] in set(chosen)]
        return docs, {"rule": "whole writers, random.Random(0) order of sorted ids, <= 50 forms; writer-disjoint",
                      "writers": sorted(chosen)}
    if dataset == "KHATT":                       # ~10 % of TRAIN paragraphs, whole writers
        target = round(0.1 * len(items))
        by_writer = {}
        for it in items:
            by_writer.setdefault(it["writer"], []).append(it["document"])
        writers = sorted(by_writer)
        random.Random(0).shuffle(writers)
        chosen, total = [], 0
        for w in writers:
            if total + len(by_writer[w]) <= target:
                chosen.append(w)
                total += len(by_writer[w])
            if total == target:
                break
        docs = [it["document"] for it in items if it["writer"] in set(chosen)]
        return docs, {"rule": f"whole writers, random.Random(0) order of sorted ids, <= {target} paragraphs "
                              f"(round(0.1 x {len(items)})); writer-disjoint", "writers": sorted(chosen)}
    raise ValueError(dataset)


def write_internal_dev(dataset):
    """data/<dataset>/splits/{line,paragraph}_internal_dev_document_holdout.json (READ naming: train_core_doc /
    dev_document); every dev sample is a TRAINING sample of a held-out scan."""
    docs, meta = internal_dev_documents(dataset)
    dset = set(docs)
    os.makedirs(splits_dir(dataset), exist_ok=True)
    out = {}
    for level in ("line", "paragraph"):
        items = build_items(dataset, level, "train")
        dev = [it["name"] for it in items if it["document"] in dset]
        rest_docs = {it["document"] for it in items if it["document"] not in dset}
        assert not rest_docs & dset
        if meta["writers"] is not None:
            rest_w = {it["writer"] for it in items if it["document"] not in dset}
            assert not rest_w & set(meta["writers"]), "writer overlap"
        rec = {"name": f"{level}_internal_dev_document_holdout", "dataset": dataset, "created": "2026-11-29" if dataset == "KHATT" else "2026-11-22",
               "label": "dev_document: held-out TRAIN scans for localiser / page-level choices (D-048)"
                 + ("; KHATT D-057: held-out TRAIN writers (document = paragraph id)" if dataset == "KHATT" else ""),
               "rule": meta["rule"], "source_split": "train", "documents": sorted(dset, key=str),
               "writers": meta["writers"], "dev_internal": dev, "dev_count": len(dev),
               "train_core_count": len(items) - len(dev), "n_documents": len(dset)}
        json.dump(rec, open(os.path.join(splits_dir(dataset), f"{level}_internal_dev_document_holdout.json"), "w"),
                  indent=1)
        out[level] = {"dev": len(dev), "train_core": len(items) - len(dev)}
    return out


def write_split_manifest(dataset):
    """data/<dataset>/splits/<dataset>_splits.json: sample names + document / writer ids for train and valid, counts
    only for test, and the labels.pkl SHA-256 of every formatted set (the run provenance hashes this file)."""
    c = CORPORA[dataset]
    man = {"dataset": dataset, "formatted": {l: c[l] for l in ("line", "paragraph")},
           "labels_sha256": {l: sha256_file(os.path.join(FORMATTED, c[l], "labels.pkl")) for l in ("line", "paragraph")},
           "counts": split_counts(dataset), "expected_counts": c["expected"], "levels": {}}
    for level in ("line", "paragraph"):
        man["levels"][level] = {s: [{"name": it["name"], "document": it["document"], "writer": it["writer"]}
                                    for it in build_items(dataset, level, s)] for s in ("train", "valid")}
        man["levels"][level]["test"] = {"n": man["counts"][level]["test"]["labels"]}
    os.makedirs(splits_dir(dataset), exist_ok=True)
    path = os.path.join(splits_dir(dataset), f"{dataset}_splits.json")
    json.dump(man, open(path, "w"), indent=1)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(CORPORA))
    ap.add_argument("--write", action="store_true", help="write split manifest + internal dev split")
    ap.add_argument("--mean-std", action="store_true")
    a = ap.parse_args()
    print(json.dumps({"counts": split_counts(a.dataset), "charset": len(corpus_charset(a.dataset))}))
    if a.write:
        print("manifest", write_split_manifest(a.dataset))
        print("internal dev", write_internal_dev(a.dataset))
    if a.mean_std:
        print("mean/std/n", train_mean_std(a.dataset))


if __name__ == "__main__":
    main()
