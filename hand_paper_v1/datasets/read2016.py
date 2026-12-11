"""READ 2016 samples for the five arXiv v1 levels, on the reconstructed Table V splits.

Sources (all 150 dpi, DAN's READ 2016 construction, see audit/READ2016_ARXIV_V1_DATA_RECONSTRUCTION.md):
  line cropped from the raw 300-dpi scan by the TextLine box, halved (PIL bilinear), as DAN's
               `format_read2016_line`; order = the v1 split manifest
  paragraph formatted/READ_2016_paragraph_dan
  single_page formatted/READ_2016_page_sem_dan
  double_page formatted/READ_2016_double_page_sem_dan
  triple_page ARXIV_V1_TRIPLE_RECONSTRUCTION: the manifest's three scans, their single-page images
               concatenated horizontally (bottom-padded white if heights differ) and their page labels
               (each "ⓟ... Ⓟ") concatenated, exactly as DAN builds double pages
Charset: the 99 symbols of READ_2016_page_sem_dan (89 characters + 10 layout tokens).

 corpus dimension: `data.dataset` READ_2016 (default; everything above, unchanged) | RIMES_2011 | IAM_RWTH
(line and paragraph levels from formatted/, charset from the corpus' own labels.pkl; hand_paper_v1/datasets/corpora.py).
"""
import json
import os
import pickle
import random

import numpy as np
import torch
from PIL import Image

from hand_paper_v1.datasets import corpora
from hand_paper_v1.datasets import read2016_v1_splits as splits

ROOT = splits.ROOT
FORMATTED = os.path.join(ROOT, "formatted")
INTERNAL_SPLIT_DIR = os.path.join(ROOT, "experiments", "paragraph_recovery", "splits")   # tracked internal TRAIN splits
SETS = {"paragraph": "READ_2016_paragraph_dan", "single_page": "READ_2016_page_sem_dan",
        "double_page": "READ_2016_double_page_sem_dan"}
LAYOUT_BEGIN, LAYOUT_END = "ⓟⓝⓢⓐⓑ", "ⓅⓃⓈⒶⒷ"


LINE_CACHE = os.path.join(FORMATTED, "READ_2016_line_arxiv_v1")


def line_cache_dir(margin_right=0):
    """One materialised cache per right crop margin (px at 150 dpi); 0 = the original DAN-identical crops."""
    return LINE_CACHE if not margin_right else f"{LINE_CACHE}_r{int(margin_right)}"


def _crop_box(b, img_w, margin_right=0):
    return (b["left"], b["top"], min(img_w, b["right"] + 2 * int(margin_right)), b["bottom"])   # 300 dpi scan


def crop_line(it, margin_right=0):
    img = Image.open(it["scan_path"]).convert("RGB")
    crop = img.crop(_crop_box(it["box"], img.width, margin_right))
    return np.array(crop.resize((max(1, crop.width // 2), max(1, crop.height // 2)), Image.BILINEAR))


JITTER_PAD = {"left": 8, "right": 32, "top": 6, "bottom": 6}     # cache padding (150-dpi px)


def jitter_cache_dir():
    return f"{LINE_CACHE}_jit"


def materialize_jitter_cache(cfg):
    """Train lines cropped with JITTER_PAD extra context on every side (150 dpi), plus the padding
    actually available after clipping to the scan, so training can sample a random crop window."""
    ds = READ2016Level("line", "train", cfg)
    d = os.path.join(jitter_cache_dir(), "train")
    os.makedirs(d, exist_ok=True)
    meta, scan, img = {}, None, None
    for it in ds.items:
        if it["scan_path"] != scan:
            scan, img = it["scan_path"], Image.open(it["scan_path"]).convert("RGB")
        b = it["box"]
        l = max(0, b["left"] - 2 * JITTER_PAD["left"]); r = min(img.width, b["right"] + 2 * JITTER_PAD["right"])
        t = max(0, b["top"] - 2 * JITTER_PAD["top"]); bo = min(img.height, b["bottom"] + 2 * JITTER_PAD["bottom"])
        crop = img.crop((l, t, r, bo))
        Image.fromarray(np.array(crop.resize((max(1, crop.width // 2), max(1, crop.height // 2)), Image.BILINEAR))).save(
            os.path.join(d, it["name"] + ".png"))
        meta[it["name"]] = {"left": int(b["left"] - l) // 2, "right": int(r - b["right"]) // 2,
                            "top": int(b["top"] - t) // 2, "bottom": int(bo - b["bottom"]) // 2}
    json.dump(meta, open(os.path.join(jitter_cache_dir(), "pad.json"), "w"))


def materialize_lines(cfg, splits_=("train", "valid", "test")):
    """Write every line crop once (lossless PNG, 150 dpi) to formatted/READ_2016_line_arxiv_v1[_r<m>]/ (git-ignored);
    pixel-identical to cropping on the fly. Each scan is decoded once. Uses the config's crop margin."""
    m = ((cfg["data"].get("line_crop_margin") or {}).get("right", 0))
    cache = line_cache_dir(m)
    for split in splits_:
        ds = READ2016Level("line", split, cfg)
        os.makedirs(os.path.join(cache, split), exist_ok=True)
        scan, img = None, None
        for it in ds.items:
            path = os.path.join(cache, split, it["name"] + ".png")
            if os.path.exists(path):
                continue
            if it["scan_path"] != scan:
                scan, img = it["scan_path"], Image.open(it["scan_path"]).convert("RGB")
            crop = img.crop(_crop_box(it["box"], img.width, m))
            Image.fromarray(np.array(crop.resize((max(1, crop.width // 2), max(1, crop.height // 2)),
                                                 Image.BILINEAR))).save(path)


def line_geometry(img, geo):
    """ line geometry, applied to every line image (real and synthetic, every split) before augmentation.
    geo: None = native 150-dpi height (DAN); {"scale": s} = both sides x s; {"height": h} = fixed height h,
    aspect ratio kept. PIL bilinear (area-averaging when downscaling)."""
    if not geo:
        return img
    h, w = img.shape[:2]
    s = geo["scale"] if "scale" in geo else geo["height"] / h
    size = (max(1, round(w * s)), max(1, round(h * s)))
    return np.array(Image.fromarray(img).resize(size, Image.BILINEAR))


def fractional_boxes(lines, top, h, w):
    """Line boxes (paragraph image coords) -> fractions of a crop starting at row `top` of height h, width w."""
    out = []
    for l in lines:
        t, b = (l["top"] - top) / h, (l["bottom"] - top) / h
        out.append((min(max(t, 0.0), 1.0), min(max(b, 0.0), 1.0), min(max(l["left"] / w, 0.0), 1.0),
                    min(max(l["right"] / w, 0.0), 1.0)))
    return out


def line_window(img, lines, k, rng=random, with_top=False):
    """k consecutive real lines of a paragraph: rows cut at the midpoints between neighbouring line boxes (the
    first / last window keeps the image border); label = exactly those line texts."""
    s = rng.randrange(len(lines) - k + 1)
    e = s + k - 1
    top = 0 if s == 0 else (lines[s - 1]["bottom"] + lines[s]["top"]) // 2
    bot = img.shape[0] if e == len(lines) - 1 else (lines[e]["bottom"] + lines[e + 1]["top"]) // 2
    if bot - top < 20:                                   # overlapping / out-of-order boxes: use the boxes' extent
        top = min(l["top"] for l in lines[s:e + 1])
        bot = max(l["bottom"] for l in lines[s:e + 1])
    top, bot = max(0, top), min(img.shape[0], bot)
    if bot - top < 20:                                   # still degenerate: keep the whole paragraph
        r = (img, "\n".join(l["text"] for l in lines))
        return r + (0, lines) if with_top else r
    r = (img[top:bot], "\n".join(l["text"] for l in lines[s:e + 1]))
    return r + (top, lines[s:e + 1]) if with_top else r


def load_charset(cfg=None):
    """READ 2016 charset; with a config whose `data.dataset` is another corpus, that corpus' charset."""
    if corpora.dataset_of(cfg) != corpora.DEFAULT_DATASET:
        return corpora.corpus_charset(corpora.dataset_of(cfg))
    return sorted(pickle.load(open(os.path.join(FORMATTED, SETS["single_page"], "labels.pkl"), "rb"))["charset"])


def text_stats(text, level):
    pages = max(1, text.count("ⓟ"))
    regions = max(1, sum(text.count(t) for t in "ⓝⓐⓑ"))
    lines = text.count("\n") + regions
    return {"pages": pages, "regions": regions, "lines": lines, "chars": len(text)}


class READ2016Level(torch.utils.data.Dataset):
    def __init__(self, level, split, cfg, charset=None, limit=None, synthetic=None, p_synthetic=0.0, augment=False):
        """synthetic: a zero-argument factory returning a SyntheticDocumentGenerator (built lazily inside each
        DataLoader worker); p_synthetic: probability that a training sample is synthetic (Alg. 1 l.10);
        augment: DAN's augmentation (A-36) on training images. All three apply to the train split only."""
        self.level, self.split = level, split
        self.dataset = corpora.dataset_of(cfg)
        assert split in ("train", "train_core", "train_core_doc", "oof_A_train", "oof_B_train") or (not synthetic and not augment), \
            "synthetic data / augmentation are train-only"
        self.synthetic_factory, self.p_synthetic, self.augment = synthetic, p_synthetic, augment
        self.aug_level = cfg["curriculum"]["augmentation_level"] if augment else None
        self.ink_fade = cfg["curriculum"].get("ink_fade") if augment else None
        self.aug_fill = cfg["curriculum"].get("aug_fill", "white")                    # R2B-FILL
        self.aug_preset = cfg["curriculum"].get("aug_preset", "page")                 # R2B-LINEPRESET/AUGMOD/AUGSTR
        self.geometry = cfg["data"].get("line_geometry") if level == "line" else None
        self.margin_right = ((cfg["data"].get("line_crop_margin") or {}).get("right", 0)) if level == "line" else 0
        self.jitter = cfg["data"].get("line_crop_jitter") if (level == "line" and split == "train") else None
        self._jit_pad = None
        self._gen = None
        # paragraph recovery: line-count curriculum (shared with DataLoader workers; 0 = whole paragraphs)
        self.max_lines = None
        if level == "paragraph" and split in ("train", "train_core", "train_core_doc"):
            import multiprocessing as mp
            self.max_lines = mp.Value("i", 0)
        self.photometric = cfg["data"].get("photometric_norm")                       # pn_a / pn_b / pn_c / None
        self.mean = np.array(cfg["data"]["image_mean"], dtype=np.float32)
        self.std = np.array(cfg["data"]["image_std"], dtype=np.float32)
        self.charset = charset or load_charset(cfg)
        self.index = {c: i for i, c in enumerate(self.charset)}
        self.items = self._build()
        if split in OOF_SPLITS:                          # mT5 recovery: scan-disjoint TRAIN line folds
            d = os.path.join(ROOT, "experiments", "mt5_recovery", "splits")
            parts = split.split("_")                     # oof_A | oof_A_train | oof_A_dev
            if len(parts) == 2:
                keep_scans = set(json.load(open(os.path.join(d, "line_oof_folds.json")))["folds"][parts[1]])
            else:
                keep_scans = set(json.load(open(os.path.join(d, f"oof_fold_{parts[1].lower()}_{parts[2]}.json")))["scans"])
            self.items = [it for it in self.items if os.path.basename(it["scan_path"]) in keep_scans]
        elif split in INTERNAL_SPLITS:                   # paragraph recovery: train_core / dev_internal of TRAIN
            suffix = "_document_holdout" if split in ("train_core_doc", "dev_document") else ""
            sdir = INTERNAL_SPLIT_DIR if self.dataset == corpora.DEFAULT_DATASET else corpora.splits_dir(self.dataset)
            dev = set(json.load(open(os.path.join(sdir, f"{level}_internal_dev{suffix}.json")))["dev_internal"])
            keep = (lambda n: n in dev) if split in ("dev_internal", "dev_document") else (lambda n: n not in dev)
            self.items = [it for it in self.items if keep(it["name"])]
        if limit:
            self.items = self.items[:limit]

    def _build(self):
        lvl, s = self.level, ("train" if self.split in INTERNAL_SPLITS + OOF_SPLITS else self.split)
        if self.dataset != corpora.DEFAULT_DATASET:      # RIMES_2011 / IAM_RWTH line and paragraph
            assert self.split not in OOF_SPLITS, "OOF folds are READ-only"
            return corpora.build_items(self.dataset, lvl, s)
        if lvl in SETS:
            gt = pickle.load(open(os.path.join(FORMATTED, SETS[lvl], "labels.pkl"), "rb"))["ground_truth"][s]
            names = sorted(gt, key=lambda n: int(n.split("_")[1].split(".")[0]))
            return [{"name": n, "image": os.path.join(FORMATTED, SETS[lvl], s, n), "text": gt[n]["text"],
                     "lines": gt[n].get("lines")} for n in names]
        manifest = json.load(open(os.path.join(ROOT, "experiments", "arxiv_v1_reproduction", "manifests",
                                               "READ_2016_v1_splits.json")))
        if lvl == "triple_page":
            page_m = json.load(open(os.path.join(ROOT, "experiments", "benchmark_suite", "manifests",
                                                 "READ_2016_page_sem_dan.json")))
            gt = pickle.load(open(os.path.join(FORMATTED, SETS["single_page"], "labels.pkl"), "rb"))["ground_truth"][s]
            by_scan = {x["source_scan"]: x["name"] for x in page_m["splits"][s]["samples"]}
            items = []
            for t in manifest["levels"]["triple_page"]["splits"][s]["samples"]:
                names = [by_scan[sc] for sc in t["scans"]]
                items.append({"name": t["name"], "pages": [os.path.join(FORMATTED, SETS["single_page"], s, n) for n in names],
                              "text": "".join(gt[n]["text"] for n in names), "scans": t["scans"]})
            return items
        if lvl == "line":
            pages = {os.path.basename(os.path.realpath(p["img_path"])): p
                     for p in splits._RawView(os.path.join(FORMATTED, "_read_raw_view")).preformat_read2016()[s]}
            items = []
            for x in manifest["levels"]["line"]["splits"][s]["samples"]:
                p = pages[x["scan"]]
                line = p["text_regions"][x["region"]]["lines"][x["line"]]
                items.append({"name": x["name"], "scan_path": p["img_path"], "box": line["coords"], "text": line["label"]})
            return items
        raise ValueError(lvl)

    def __len__(self):
        return len(self.items)

    def _image(self, it):
        if "image" in it:
            return np.array(Image.open(it["image"]).convert("RGB"))
        if "pages" in it:
            ims = [np.array(Image.open(p).convert("RGB")) for p in it["pages"]]
            h = max(i.shape[0] for i in ims)
            ims = [np.pad(i, ((0, h - i.shape[0]), (0, 0), (0, 0)), constant_values=255) for i in ims]
            return np.concatenate(ims, axis=1)
        if self.jitter:                                    # random crop window, train only
            if self._jit_pad is None:
                self._jit_pad = json.load(open(os.path.join(jitter_cache_dir(), "pad.json")))
            a = np.array(Image.open(os.path.join(jitter_cache_dir(), "train", it["name"] + ".png")).convert("RGB"))
            pad, j = self._jit_pad[it["name"]], self.jitter
            H, W = a.shape[:2]
            l = pad["left"] - random.randint(0, min(j["left"], pad["left"]))
            r = W - pad["right"] + min(pad["right"], random.randint(*j["right"]))
            t = pad["top"] - random.randint(0, min(j["vertical"], pad["top"]))
            b = H - pad["bottom"] + random.randint(0, min(j["vertical"], pad["bottom"]))
            return a[t:b, l:r]
        cached = os.path.join(line_cache_dir(self.margin_right), self.split, it["name"] + ".png")
        if os.path.exists(cached):
            return np.array(Image.open(cached).convert("RGB"))
        return crop_line(it, self.margin_right)

    def encode(self, text):
        return [self.index[c] for c in text]

    def __getitem__(self, i):
        it = self.items[i]
        name, synthetic = it["name"], False
        line_boxes = None
        if self.synthetic_factory is not None and random.random() < self.p_synthetic:
            if self._gen is None:
                self._gen = self.synthetic_factory()
                self._gen.rng = random.Random(random.getrandbits(64))
            k = self.max_lines.value if self.max_lines is not None else 0
            self._gen.max_lines = k or None
            img, text = self._gen.sample(self.level)
            name, synthetic = f"synthetic_{self.level}", True
        else:
            img, text = self._image(it), it["text"]
            k = self.max_lines.value if self.max_lines is not None else 0
            boxes_src, top = it.get("lines"), 0
            if k and it.get("lines") and len(it["lines"]) > k:
                img, text, top, boxes_src = line_window(img, it["lines"], k, with_top=True)
            if boxes_src and self.level == "paragraph":   # recovery: line-box supervision (training only)
                line_boxes = fractional_boxes(boxes_src, top, img.shape[0], img.shape[1])
        img = line_geometry(img, self.geometry)
        if self.augment:
            from hand_paper_v1.datasets.augmentation import augment   # A-36 presets
            img = augment(img, self.aug_level, self.ink_fade, self.aug_fill, self.aug_preset)
            if img.shape[2] == 1:
                img = np.repeat(img, 3, axis=2)
        if self.photometric:                             # recovery: per-image photometric normalisation
            from hand_paper_v1.datasets.photometric import apply as photometric
            img = photometric(img if img.shape[2] == 3 else np.repeat(img, 3, axis=2), self.photometric)
        img = (img.astype(np.float32) - self.mean) / self.std
        return {"name": name, "image": torch.from_numpy(img).permute(2, 0, 1).contiguous(), "text": text,
                "ids": self.encode(text), "stats": text_stats(text, self.level), "level": self.level,
                "synthetic": synthetic, "line_boxes": line_boxes}


PAD_MULTIPLE = (32, 128)


def bucket(n, m):
    """Round a padded batch size up to a multiple of m: repeated shapes reuse cuDNN plans (a new shape costs
    ~3 s of plan setup on the RTX PRO 6000). True sizes still define every mask, so results are unchanged
    up to zero-padding at the image border, as in DAN's batch padding."""
    return -(-n // m) * m


PAD = {"value": "zero"}   # POST_TEST R2B-PADPAPER: "zero" (legacy) or "paper" (per-image median, normalised)
CANVAS = {}          # `data.canvas`: level -> (H, W) fixed padded size, or a per-image rule dict
                     # {h_multiple, h_min, w_multiple, w_min}; absent = legacy batch-max bucket


INTERNAL_SPLITS = ("train_core", "dev_internal", "train_core_doc", "dev_document")
OOF_SPLITS = ("oof_A", "oof_B", "oof_A_train", "oof_A_dev", "oof_B_train", "oof_B_dev")   # mT5 recovery, line level, TRAIN only
# train_core / dev_internal: data/READ_2016/splits/<level>_internal_dev.json (random contiguous blocks);
# train_core_doc / dev_document: <level>_internal_dev_document_holdout.json (scan-disjoint, last 35 train scans)


class HW(tuple):
    """(h, w) true image size that also carries the image's own canvas: the region every encoder
    statistic is taken over under `encoder.padding_invariant`. canvas None = the true size."""

    def __new__(cls, hw, canvas=None):
        t = super().__new__(cls, (int(hw[0]), int(hw[1])))
        t.canvas = None if canvas is None else (int(canvas[0]), int(canvas[1]))
        return t

    def __getnewargs__(self):
        return (tuple(self), self.canvas)


def set_canvas(cfg):
    """Install the run's per-level canvas (call after loading the config, before building loaders)."""
    CANVAS.clear()
    CANVAS.update({k: (dict(v) if isinstance(v, dict) else tuple(v)) for k, v in (cfg["data"].get("canvas") or {}).items()})
    PAD["value"] = cfg["data"].get("pad_value", "zero")


def own_canvas(rule, h, w):
    """ per-image canvas: depends only on this image's (h, w)."""
    up = lambda n, m: -(-n // m) * m
    return max(rule.get("h_min", 0), up(h, rule["h_multiple"])), max(rule.get("w_min", 0), up(w, rule["w_multiple"]))


def fit_to_canvas(img, H, W):
    """Aspect-preserving bilinear downscale of a (3,h,w) normalised image that exceeds the canvas (train-side only in practice; every validation line fits 192x768)."""
    _, h, w = img.shape
    if h <= H and w <= W:
        return img, False
    r = min(H / h, W / w)
    size = (max(1, int(h * r)), max(1, int(w * r)))
    return torch.nn.functional.interpolate(img[None], size=size, mode="bilinear", align_corners=False)[0], True


def pad_images(images, level):
    """Pad (3,h,w) images to the level's fixed canvas or, without one, to the bucketed batch maximum."""
    canvas = CANVAS.get(level)
    if isinstance(canvas, dict):                         # each image on its own deterministic canvas
        canv = [own_canvas(canvas, im.shape[1], im.shape[2]) for im in images]
        H, W = max(c[0] for c in canv), max(c[1] for c in canv)
    elif canvas:
        images = [fit_to_canvas(im, *canvas)[0] for im in images]
        H, W = canvas
        canv = [canvas] * len(images)
    else:
        H = bucket(max(im.shape[1] for im in images), PAD_MULTIPLE[0])
        W = bucket(max(im.shape[2] for im in images), PAD_MULTIPLE[1])
        canv = [None] * len(images)
    x = torch.zeros(len(images), 3, H, W)
    for k, im in enumerate(images):
        if PAD["value"] == "paper":
            x[k] = im.reshape(3, -1).median(dim=1).values.view(3, 1, 1)
        x[k, :, :im.shape[1], :im.shape[2]] = im
    return x, [HW((im.shape[1], im.shape[2]), c) for im, c in zip(images, canv)]


def collate(batch, num_symbols):
    eot, sot, pad = num_symbols, num_symbols + 1, num_symbols + 2
    images, hw = pad_images([b["image"] for b in batch], batch[0]["level"])
    T = max(len(b["ids"]) for b in batch) + 1
    tokens_in = torch.full((len(batch), T), pad, dtype=torch.long)
    targets = torch.full((len(batch), T), pad, dtype=torch.long)
    for i, b in enumerate(batch):
        ids = torch.tensor(b["ids"], dtype=torch.long)
        tokens_in[i, 0] = sot
        tokens_in[i, 1:len(ids) + 1] = ids
        targets[i, :len(ids)] = ids
        targets[i, len(ids)] = eot
    return {"images": images, "image_hw": hw, "tokens_in": tokens_in, "targets": targets,
            "texts": [b["text"] for b in batch], "names": [b["name"] for b in batch],
            "line_boxes": [b.get("line_boxes") for b in batch],
            "stats": [b["stats"] for b in batch], "level": batch[0]["level"]}


def synthetic_factory(cfg, seed=0, text_split="train"):
    """Picklable factory for SyntheticDocumentGenerator from training data only (frozen font manifest).
    text_split: line split whose texts are rendered (an OOF fold renders only its own fold's texts)."""
    return _SynthFactory(cfg, seed, text_split)


class _SynthFactory:
    def __init__(self, cfg, seed, text_split="train"):
        self.cfg, self.seed, self.text_split = cfg, seed, text_split

    def __call__(self):
        from hand_paper_v1.datasets.synthetic import SyntheticLineGenerator
        from hand_paper_v1.datasets.synthetic_documents import SyntheticDocumentGenerator
        cfg = self.cfg
        texts = [it["text"] for it in READ2016Level("line", self.text_split, cfg).items]
        if corpora.dataset_of(cfg) != corpora.DEFAULT_DATASET:        # the corpus' own training data
            paras = [{"text": it["text"], "lines": it["lines"]}
                     for it in READ2016Level("paragraph", "train", cfg).items if it["lines"]]
            line_gen = SyntheticLineGenerator(os.path.join(ROOT, cfg["pretraining"]["font_manifest"]), texts,
                                              ranges=cfg["pretraining"]["synthetic_ranges"], seed=self.seed,
                                              style=cfg["pretraining"]["synthetic_renderer"])
            return SyntheticDocumentGenerator(line_gen, texts, [], paras, [tuple(cfg["data"]["image_mean"])],
                                              seed=self.seed)
        pages = list(pickle.load(open(os.path.join(FORMATTED, SETS["single_page"], "labels.pkl"), "rb"))["ground_truth"]["train"].values())
        paras = list(pickle.load(open(os.path.join(FORMATTED, SETS["paragraph"], "labels.pkl"), "rb"))["ground_truth"]["train"].values())
        line_gen = SyntheticLineGenerator(os.path.join(ROOT, cfg["pretraining"]["font_manifest"]), texts,
                                          ranges=cfg["pretraining"]["synthetic_ranges"], seed=self.seed,
                                          style=cfg["pretraining"]["synthetic_renderer"])
        colours = [tuple(cfg["data"]["image_mean"])]
        return SyntheticDocumentGenerator(line_gen, texts, pages, paras, colours, seed=self.seed)
