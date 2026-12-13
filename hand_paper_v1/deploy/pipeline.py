"""The deployed HAND inference pipeline: one API for the Gradio app, the Colab notebook and scripts.

What runs (identical to the frozen evaluation code it calls into; nothing is re-implemented):
  line the image is one text line; HAND recognizers decode it (greedy ensemble, analysis/line_ensemble).
  paragraph line localiser ensemble -> boxes top to bottom -> crops -> HAND per line (analysis/factorized_pipeline).
  single page page localiser ensemble -> learned reading order with region labels -> crops -> HAND per line, with the
               crop-dependent decode cap (analysis/page_factorized, --order learned_blocks).
  double page reference-free gutter split, then the single-page system on each page (analysis/double_page, D2-B).
  triple page two-gutter split with the page-width constraint, then the single-page system per page (T3B).
  rescored the line decoder above replaced by ensemble N-best rescoring (postprocess/final_pp).

HAND itself only reads text lines here: the layout (line boxes, reading order, region types, page split) comes from the
factorised document stage, not from the end-to-end decoder of the original architecture.
"""
import threading
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from hand_paper_v1.deploy import registry
from hand_paper_v1.deploy.assets import Bundle, default_device
from hand_paper_v1.deploy.preprocess import InputError, validate

LOCK = threading.RLock()        # the frozen modules keep per-run settings in module globals: one inference at a time
BATCH = 32


@dataclass
class Line:
    text: str
    box: dict = None                    # top / bottom / left / right in working-resolution (150 dpi) pixels
    page: int = 0
    region: str = None                  # predicted region type (body / annotation / page_number), page levels only
    block: int = 0                      # text block: lines of one block are joined by newlines
    greedy_text: str = None             # standard (greedy) transcription when rescoring ran
    rescored: bool = False              # True when the rescorer changed this line


@dataclass
class Result:
    corpus: str
    level: str
    decoding: str
    text: str                           # readable: newline between lines, blank line between blocks / pages
    evaluated_text: str                 # the string the paper's metric is computed on (frozen joining rule)
    greedy_text: str = None             # standard transcription when rescoring ran
    lines: list = field(default_factory=list)
    page_splits: list = field(default_factory=list)
    image_size: tuple = None
    direction: str = "ltr"
    models: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    device: str = "cpu"
    warnings: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


def crop_margin(cfg):
    from hand_paper_v1.analysis.factorized_pipeline import crop_margin as cm
    return cm(cfg)


class HANDSystem:
    """All models of one corpus. `ensemble=False` uses the single reported model instead of the frozen ensemble
    (faster on CPU; not the configuration behind the page-level numbers)."""

    def __init__(self, corpus, bundle=None, device=None, ensemble=True):
        registry.corpus_info(corpus)
        self.corpus, self.ensemble = corpus, ensemble
        self.bundle = bundle if isinstance(bundle, Bundle) else Bundle(bundle)
        if corpus not in self.bundle.systems:
            raise registry.UnsupportedConfiguration(f"the model bundle has no {corpus} system")
        self.sys = self.bundle.systems[corpus]
        self.device = default_device(device) if not isinstance(device, torch.device) else device
        self.bundle.prefetch(corpus)
        names = self.sys["recognizers"] if ensemble else [self.sys["single_model"]]
        self.models, self.cfg, self.charset = [], None, None
        for n in names:
            m, cfg, cs = self.bundle.recognizer(corpus, n, self.device)
            assert self.charset in (None, cs) and (self.cfg is None or self.cfg["data"]["dataset"] == cfg["data"]["dataset"])
            self.cfg, self.charset = self.cfg or cfg, cs
            self.models.append(m)
        self.recognizer_names = names
        self.mean = np.array(self.cfg["data"]["image_mean"], np.float32)
        self.std = np.array(self.cfg["data"]["image_std"], np.float32)
        self.margin = crop_margin(self.cfg)
        self.localizers, self.geometry = {}, {}
        for key in ("paragraph", "page"):
            if key in self.sys:
                nets = [self.bundle.localizer(corpus, n, self.device) for n in self.sys[key]["localizers"]]
                geos = {tuple(sorted(g.items())) for _, g in nets}
                assert len(geos) == 1, "localiser ensemble members with different geometry"
                self.localizers[key] = [n for n, _ in nets]
                self.geometry[key] = nets[0][1]
        self.ro_model = self.bundle.reading_order(corpus) if "page" in self.sys else None
        self.rescorer = None
        self._batch = {}

    @property
    def direction(self):
        return registry.CORPORA[self.corpus]["direction"]

    def load_rescorer(self):
        if self.rescorer is None:
            registry.check(self.corpus, "line", "rescored", self.bundle.manifest)
            if not self.ensemble:
                raise registry.UnsupportedConfiguration("the rescoring weights were fitted on the ensemble's N-best "
                                                        "lists; rescoring is available with the ensemble only")
            from hand_paper_v1.deploy.rescore import Rescorer
            self.bundle.prefetch(self.corpus, rescorer=True)
            self.rescorer = Rescorer(self.bundle, self.corpus, self.device)
            self.rescorer.charset = self.charset
        return self.rescorer

    # ------------------------------------------------------------------ components

    @torch.no_grad()
    def localize(self, rgb, key):
        """Line boxes of one image (analysis/double_page.System.localize = localizer.train.predict, in memory)."""
        from PIL import Image
        from hand_paper_v1.localizer.model import GEOM, decode, set_geometry
        set_geometry(**self.geometry[key])
        im = Image.fromarray(rgb).convert("L")
        W, H = im.size
        s = GEOM["in_scale"]
        im = im.resize((max(8, int(round(W * s))), max(8, int(round(H * s)))), Image.BILINEAR)
        x = np.asarray(im, np.float32) / 255.0
        Hp, Wp = -(-x.shape[0] // 16) * 16, -(-x.shape[1] // 16) * 16
        X = torch.ones(1, 1, Hp, Wp)
        X[0, 0, :x.shape[0], :x.shape[1]] = torch.from_numpy(x)
        X = X.to(self.device)
        p = torch.stack([torch.sigmoid(n(X))[0] for n in self.localizers[key]]).mean(0).cpu().numpy()
        h, w = int(np.ceil(H * s / 4)), int(np.ceil(W * s / 4))
        return decode(p[:h, :w], H, W, self.sys[key]["thr"])

    def batch_size(self, decoding):
        """Line crops per decoding batch. Every corpus pads lines to a fixed canvas, so the batch size changes memory and
        speed only, not the output. Rescoring (16 beams per crop and model) needs about 1.6 GiB of GPU memory per crop (1.8 assumed)
        with the six-model ensemble; read_lines halves the batch again if the GPU still runs out of memory."""
        key = ("rescored" if decoding == "rescored" else "greedy")
        if key not in self._batch and self.device.type != "cuda":
            self._batch[key] = BATCH
        if key not in self._batch:
            gib = torch.cuda.get_device_properties(self.device).total_memory / 2 ** 30
            per = 1.8 * len(self.models) / 6 if key == "rescored" else 0.25 * len(self.models) / 6
            self._batch[key] = int(max(1, min(BATCH, (gib - 3) // max(per, 1e-3))))
        return self._batch[key]

    @torch.no_grad()
    def read_lines(self, crops, decoding):
        """Line crops -> (texts, greedy texts or None, changed flags or None)."""
        from hand_paper_v1.analysis.line_ensemble import ensemble_decode
        from hand_paper_v1.datasets.read2016 import pad_images
        texts, greedy, changed = [], [], []
        key = "rescored" if decoding == "rescored" else "greedy"
        k = 0
        while k < len(crops):
            bs = self.batch_size(decoding)
            ims = [torch.from_numpy((c.astype(np.float32) - self.mean) / self.std).permute(2, 0, 1) for c in crops[k:k + bs]]
            x, hw = pad_images(ims, "line")
            x = x.to(self.device)
            xs = [x] * len(self.models)
            try:
                if decoding == "rescored":
                    ids, gids, ch = self.rescorer.decode(self.models, xs, hw, "line")
                else:
                    ids = ensemble_decode(self.models, xs, hw, "line")
            except torch.cuda.OutOfMemoryError:
                del x, xs
                for m in self.models:                               # caches of the interrupted decode
                    for z in m.modules():
                        if hasattr(z, "kv_memo"):
                            z.kv_memo = None
                torch.cuda.empty_cache()
                if bs == 1:
                    raise
                self._batch[key] = max(1, bs // 2)                 # remembered for the rest of the session
                continue
            if decoding == "rescored":
                greedy += ["".join(self.charset[t] for t in s) for s in gids]
                changed += ch
            texts += ["".join(self.charset[t] for t in s) for s in ids]
            k += len(ims)
        return texts, (greedy if decoding == "rescored" else None), (changed if decoding == "rescored" else None)

    def _crop(self, rgb, b):
        from hand_paper_v1.analysis.factorized_pipeline import crop
        return crop(rgb, b, self.margin)

    def _page(self, rgb, decoding, page, dx):
        """The frozen single-page system on one page image -> lines (boxes in the page's frame shifted by dx)."""
        from hand_paper_v1.localizer.reading_order import order
        raw = self.localize(rgb, "page")
        boxes, _ = order([dict(b) for b in raw], rgb.shape[1], rgb.shape[0], model=self.ro_model)
        blocks, layout = (order.last_blocks, order.last_layout) if boxes else ([], [])
        texts, greedy, changed = self.read_lines([self._crop(rgb, b) for b in boxes], decoding)
        return [Line(text=t, box={q: int(b[q]) + (dx if q in ("left", "right") else 0) for q in ("top", "bottom", "left", "right")},
                     page=page, region=layout[k][0], block=blocks[k], greedy_text=greedy[k] if greedy else None,
                     rescored=bool(changed[k]) if changed else False)
                for k, (t, b) in enumerate(zip(texts, boxes))]

    # ------------------------------------------------------------------ API

    def recognize(self, rgb, level, decoding="greedy"):
        registry.check(self.corpus, level, decoding, self.bundle.manifest)
        rgb = validate(np.asarray(rgb), level)
        if decoding == "rescored":
            self.load_rescorer()
        from hand_paper_v1.analysis.line_ensemble import set_line_cap
        from hand_paper_v1.datasets.read2016 import set_canvas
        t0 = time.time()
        warnings = []
        with LOCK:
            set_canvas(self.cfg)
            if level in registry.PAGE_LEVELS:
                set_line_cap(*self.sys["page"]["line_cap"])
            else:
                set_line_cap(None, None)
            splits = []
            if level == "line":
                texts, greedy, changed = self.read_lines([rgb], decoding)
                lines = [Line(text=texts[0], box={"top": 0, "bottom": rgb.shape[0], "left": 0, "right": rgb.shape[1]},
                              greedy_text=greedy[0] if greedy else None, rescored=bool(changed and changed[0]))]
            elif level == "paragraph":
                boxes = self.localize(rgb, "paragraph")
                texts, greedy, changed = self.read_lines([self._crop(rgb, b) for b in boxes], decoding)
                lines = [Line(text=t, box={q: int(b[q]) for q in ("top", "bottom", "left", "right")},
                              greedy_text=greedy[k] if greedy else None, rescored=bool(changed[k]) if changed else False)
                         for k, (t, b) in enumerate(zip(texts, boxes))]
            else:
                from hand_paper_v1.deploy.frozen import load       # analysis/double_page.py, without its imports
                g = load("hand_paper_v1.analysis.double_page",
                         ["GUTTER_BAND", "TRIPLE_WIDTH", "gutter_split", "gutter_split3"])
                gutter_split, gutter_split3 = g["gutter_split"], g["gutter_split3"]
                W = rgb.shape[1]
                if level == "single_page":
                    splits = []
                elif level == "double_page":
                    splits = [gutter_split(rgb)]
                else:
                    try:
                        splits = gutter_split3(rgb)
                    except TypeError:
                        raise InputError("no valid triple-page split: each of the three pages must be 1,044-1,321 px "
                                         "wide at 150 dpi (READ 2016 page widths); check the dpi setting") from None
                edges = [0] + [int(s) for s in splits] + [W]
                lines, off = [], 0
                for k in range(len(edges) - 1):
                    pl = self._page(rgb[:, edges[k]:edges[k + 1]], decoding, k, edges[k])
                    for l in pl:
                        l.block += off
                    off = max([l.block for l in pl] + [off - 1]) + 1
                    lines += pl
            set_line_cap(None, None)
        if level != "line" and not lines:
            warnings.append("no text lines were detected")
        if any(len(l.text) >= 400 for l in lines):
            warnings.append("a line reached the 400-symbol decoding limit; the crop probably contains several lines")
        return Result(corpus=self.corpus, level=level, decoding=decoding, text=readable(lines, level),
                      evaluated_text=evaluated(lines, level), lines=lines,
                      greedy_text=readable([Line(text=l.greedy_text, block=l.block, page=l.page) for l in lines], level)
                      if decoding == "rescored" else None,
                      page_splits=[int(s) for s in splits], image_size=(int(rgb.shape[1]), int(rgb.shape[0])),
                      direction=self.direction, device=str(self.device), warnings=warnings,
                      models={"recognizers": self.recognizer_names, "ensemble": self.ensemble,
                              "localizers": self.sys.get("page" if level in registry.PAGE_LEVELS else "paragraph", {}).get("localizers", [])
                              if level != "line" else [],
                              "threshold": self.sys.get("page" if level in registry.PAGE_LEVELS else "paragraph", {}).get("thr")
                              if level != "line" else None,
                              "rescorer": {"system": self.rescorer.system, "weights": self.rescorer.weights}
                              if decoding == "rescored" else None},
                      timings={"total_s": round(time.time() - t0, 3)})


def readable(lines, level):
    """Lines joined for reading: newline within a block, blank line between blocks and pages."""
    out = []
    for k, l in enumerate(lines):
        if k:
            out.append("\n" if (l.block == lines[k - 1].block and l.page == lines[k - 1].page) else "\n\n")
        out.append(l.text)
    return "".join(out)


def evaluated(lines, level):
    """The frozen joining rule of the evaluated systems: line / paragraph newline-joined; pages newline within a block
    and nothing across blocks or pages (page_factorized mode C with learned_blocks; double_page D2-B / T3B)."""
    if level in ("line", "paragraph"):
        return "\n".join(l.text for l in lines)
    s = ""
    for k, l in enumerate(lines):
        s += ("" if k == 0 else ("\n" if (l.block == lines[k - 1].block and l.page == lines[k - 1].page) else "")) + l.text
    return s


_CACHE = {}


def get_system(corpus, bundle=None, device=None, ensemble=True, keep=1):
    """Load-on-demand cache that keeps at most `keep` corpora resident (memory bound for small hosts)."""
    key = (corpus, ensemble, str(device))
    if key not in _CACHE:
        while len(_CACHE) >= keep:
            _CACHE.pop(next(iter(_CACHE)))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        _CACHE[key] = HANDSystem(corpus, bundle=bundle, device=device, ensemble=ensemble)
    return _CACHE[key]
