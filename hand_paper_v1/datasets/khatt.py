"""KHATT (KFUPM Handwritten Arabic TexT) for the arXiv v1 reconstruction.

Local data: `formatted/KHATT_line` (4,672 / 963 / 999 lines) and `formatted/KHATT_paragraph` (986 / 220 / 213
paragraphs), written by hand/Datasets/dataset_formatters/khatt_formatter.py from the KHATT_v1.0 line-level mirror in
`KHATT/` (official train / validation / test id lists; 39 of the 1,038 test ids have no image there, so 999 test lines).

Label order. The mirror's `*_text.txt` transcriptions (used by the formatter) store every line in REVERSED character
order (visual left-to-right order). HAND keeps labels in logical (Unicode) order: `logical` reverses each line.
Verified on every TRAIN and VALID line (5,635): the reversed formatted label equals the mirror's logical-order
cp1256 transcription `KHATT/labels/<id>.txt` (whitespace-collapsed as the formatter does) exactly. The test labels exist
only in the reversed form; the same reversal is applied to them unseen. No Unicode normalisation is applied: the
labels contain no presentation forms (U+FB50-FDFF / U+FE70-FEFF) and NFC / NFKC change no TRAIN / VALID line.

Paragraphs. The formatter builds each paragraph image by stacking its line images (official line order) vertically,
15 px apart, each centred horizontally on a white canvas; it stores no boxes. `write_provenance` re-derives the line
boxes from the formatted line images (TRAIN / VALID only: every crop is pixel-identical to its line image) and writes
`formatted/KHATT_{line,paragraph}/provenance.json` (formatted name -> paragraph id, writer, source ids; boxes for
train / valid). Test entries carry ids only (from test_ids.txt and the image file names; no test image or label is
opened).

Writers: the form id (`AHTD3A<nnnn>`) is the writer (one form per writer); train / valid / test writers are disjoint
(532 / 123 / 119).

    python -m hand_paper_v1.datasets.khatt # writes the two provenance.json sidecars
"""
import json
import os
import re
from collections import OrderedDict

import numpy as np

from hand_paper_v1.training.provenance import ROOT

RAW = os.path.join(ROOT, "KHATT")
FORMATTED = os.path.join(ROOT, "formatted")
ID_FILES = {"train": "train_ids.txt", "valid": "val_ids.txt", "test": "test_ids.txt"}
ID_RE = re.compile(r"^(AHTD3A\d{4})_Para(\d+)_(\d+)$")
PARA_GAP = 15                               # khatt_formatter.stack_images_vertically(padding=15)


def logical(text):
    """Formatted (reversed, visual-order) KHATT label -> logical Unicode order, line by line."""
    return "\n".join(line[::-1] for line in text.split("\n"))


def split_ids(split):
    return [l.strip().split("/")[-1] for l in open(os.path.join(RAW, ID_FILES[split])) if l.strip()]


def _image_exists(split, sid):
    if split == "test":                     # the formatter reads test images from KHATT/data/test
        return os.path.exists(os.path.join(RAW, "data", "test", sid + ".jpg"))
    return os.path.exists(os.path.join(RAW, "images", sid + ".jpg"))


def formatted_line_ids(split):
    """Raw ids in formatted order (train_0, train_1,...): the formatter's iteration over the id list, skipping ids
    without an image. (It also skips empty labels; none occurs: the counts match labels.pkl, checked by callers.)"""
    return [s for s in split_ids(split) if _image_exists(split, s)]


def formatted_paragraphs(split):
    """[(paragraph id, [raw line ids in line-number order])] in formatted order; a paragraph with any missing line
    image is skipped, as the formatter does."""
    groups = OrderedDict()
    for s in split_ids(split):
        m = ID_RE.match(s)
        groups.setdefault(s.rsplit("_", 1)[0], []).append((int(m.group(3)), s))
    out = []
    for pid, lines in groups.items():
        lines.sort()
        if all(_image_exists(split, s) for _, s in lines):
            out.append((pid, [s for _, s in lines]))
    return out


def writer_of(sid):
    return ID_RE.match(sid).group(1)


def stacked_boxes(sizes):
    """Line boxes of a formatter-stacked paragraph from its line image sizes [(w, h)] (top to bottom)."""
    W = max(w for w, _ in sizes)
    y, boxes = 0, []
    for w, h in sizes:
        x = (W - w) // 2
        boxes.append({"top": y, "bottom": y + h, "left": x, "right": x + w})
        y += h + PARA_GAP
    return boxes


def write_provenance(verify=True):
    import pickle
    from PIL import Image
    line_lab = pickle.load(open(os.path.join(FORMATTED, "KHATT_line", "labels.pkl"), "rb"))["ground_truth"]
    para_lab = pickle.load(open(os.path.join(FORMATTED, "KHATT_paragraph", "labels.pkl"), "rb"))["ground_truth"]
    line_prov, para_prov, report = {}, {}, {}
    for split in ("train", "valid", "test"):
        ids = formatted_line_ids(split)
        assert len(ids) == len(line_lab[split]), (split, len(ids), len(line_lab[split]))
        name_of = {}
        for k, sid in enumerate(ids):
            n = f"{split}_{k}.png"
            name_of[sid] = n
            line_prov[n] = {"split": split, "source_id": sid, "document": sid.rsplit("_", 1)[0], "writer": writer_of(sid)}
        paras = formatted_paragraphs(split)
        assert len(paras) == len(para_lab[split]), (split, len(paras), len(para_lab[split]))
        n_pix = n_lines = 0
        for k, (pid, lids) in enumerate(paras):
            n = f"{split}_{k}.png"
            rec = {"split": split, "document": pid, "writer": writer_of(lids[0]), "source_ids": lids,
                   "line_names": [name_of[s] for s in lids]}
            if split != "test":                 # boxes from TRAIN / VALID line images only
                if verify:
                    assert para_lab[split][n] == "\n".join(line_lab[split][name_of[s]] for s in lids), n
                ims = [np.asarray(Image.open(os.path.join(FORMATTED, "KHATT_line", split, name_of[s]))) for s in lids]
                boxes = stacked_boxes([(a.shape[1], a.shape[0]) for a in ims])
                if verify:
                    para = np.asarray(Image.open(os.path.join(FORMATTED, "KHATT_paragraph", split, n)))
                    assert para.shape[:2] == (boxes[-1]["bottom"], max(b["right"] for b in boxes)), n
                    for a, b in zip(ims, boxes):
                        n_pix += np.array_equal(para[b["top"]:b["bottom"], b["left"]:b["right"]], a)
                        n_lines += 1
                rec["line_boxes"] = boxes
            para_prov[n] = rec
        report[split] = {"lines": len(ids), "paragraphs": len(paras), "writers": len({writer_of(s) for s in ids}),
                         "boxes_pixel_identical": [n_pix, n_lines] if split != "test" else None}
    json.dump(line_prov, open(os.path.join(FORMATTED, "KHATT_line", "provenance.json"), "w"), indent=0)
    json.dump(para_prov, open(os.path.join(FORMATTED, "KHATT_paragraph", "provenance.json"), "w"), indent=0)
    return report


def derive_split_boxes(split):
    """Line boxes of every formatter-stacked paragraph of `split`, re-derived exactly as `write_provenance` does
    (formatted line image sizes, official line order), with the same verifications: paragraph label = joined line labels,
    paragraph image size = stacked extent, every crop pixel-identical to its line image. Returns ({name: boxes}, report).

    For the test split this is part of the one-time final paragraph opening (author approval ): it refuses to
    run unless the guard's KHATT paragraph marker exists (hand_paper_v1/analysis/final_test.py), and the report and boxes
    are recorded in experiments/arxiv_v1_reconstruction/test/khatt_test_box_derivation.json."""
    import pickle
    from PIL import Image
    if split == "test":
        from hand_paper_v1.analysis.final_test import MARKERS
        assert os.path.exists(os.path.join(MARKERS, "KHATT.paragraph.opened")), \
            "KHATT test boxes are derived only inside the final paragraph test opening"
    line_lab = pickle.load(open(os.path.join(FORMATTED, "KHATT_line", "labels.pkl"), "rb"))["ground_truth"][split]
    para_lab = pickle.load(open(os.path.join(FORMATTED, "KHATT_paragraph", "labels.pkl"), "rb"))["ground_truth"][split]
    ids = formatted_line_ids(split)
    assert len(ids) == len(line_lab), (split, len(ids), len(line_lab))
    name_of = {sid: f"{split}_{k}.png" for k, sid in enumerate(ids)}
    paras = formatted_paragraphs(split)
    assert len(paras) == len(para_lab), (split, len(paras), len(para_lab))
    out, n_pix, n_lines, n_text = {}, 0, 0, 0
    for k, (pid, lids) in enumerate(paras):
        n = f"{split}_{k}.png"
        n_text += para_lab[n] == "\n".join(line_lab[name_of[s]] for s in lids)
        ims = [np.asarray(Image.open(os.path.join(FORMATTED, "KHATT_line", split, name_of[s]))) for s in lids]
        boxes = stacked_boxes([(a.shape[1], a.shape[0]) for a in ims])
        para = np.asarray(Image.open(os.path.join(FORMATTED, "KHATT_paragraph", split, n)))
        assert para.shape[:2] == (boxes[-1]["bottom"], max(b["right"] for b in boxes)), n
        for a, b in zip(ims, boxes):
            n_pix += np.array_equal(para[b["top"]:b["bottom"], b["left"]:b["right"]], a)
            n_lines += 1
        out[n] = boxes
    report = {"split": split, "paragraphs": len(paras), "lines": n_lines, "labels_joined_identical": [n_text, len(paras)],
              "boxes_pixel_identical": [n_pix, n_lines]}
    assert n_text == len(paras), report
    if split == "test":
        from hand_paper_v1.analysis.final_test import MARKERS
        json.dump({"report": report, "boxes": out}, open(os.path.join(MARKERS, "..", "khatt_test_box_derivation.json"), "w"))
    return out, report


if __name__ == "__main__":
    print(json.dumps(write_provenance(), indent=1))
