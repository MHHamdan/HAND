#!/usr/bin/env python3
"""HAND research demo (Gradio): read handwritten lines, paragraphs and pages with the released HAND systems.

    pip install -r requirements.txt -r demo/requirements.txt
    HAND_BUNDLE=/path/to/hand_bundle python demo/app.py          # local model bundle
    HAND_MODEL_REPO=<user>/<repo> python demo/app.py              # or the bundle on the Hugging Face Hub
    python demo/app.py --share                                    # also a temporary public gradio.live link

Every result comes from the real models through hand_paper_v1.deploy (the same API the notebook uses). The app holds
no model code of its own.
"""
import argparse
import html
import os
import shutil
import sys
import tempfile
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.dirname(HERE), HERE):          # repository checkout (demo/app.py) or flat Space layout (app.py)
    if os.path.isdir(os.path.join(p, "hand_paper_v1")) and p not in sys.path:
        sys.path.insert(0, p)

import gradio as gr  # noqa: E402
import torch  # noqa: E402

from hand_paper_v1.deploy import registry  # noqa: E402
from hand_paper_v1.deploy.assets import Bundle, BundleError  # noqa: E402
from hand_paper_v1.deploy.export import REGION_LABELS, annotate, to_html, write_files  # noqa: E402
from hand_paper_v1.deploy.pipeline import get_system  # noqa: E402
from hand_paper_v1.deploy.preprocess import InputError, load, page_count  # noqa: E402

TITLE = "HAND: Hierarchical Attention Network for Multi-Scale Handwritten Document Recognition and Layout Analysis"
LINKS = {"Preprint (earlier version)": "https://arxiv.org/abs/2412.18981",
         "Source code": "https://github.com/MHHamdan/HAND"}
CORPUS_LABEL = {c: f"{v['language'].split(' (')[0]} · {v['title']}" for c, v in registry.CORPORA.items()}
LABEL_CORPUS = {v: k for k, v in CORPUS_LABEL.items()}
LEVEL_LABEL = {k: v["label"] for k, v in registry.LEVELS.items()}
LABEL_LEVEL = {v: k for k, v in LEVEL_LABEL.items()}
DEC_STD, DEC_RESC = "Standard (greedy)", "Standard + N-best rescoring (side by side)"
MOD_ENS, MOD_ONE = "Ensemble (evaluated configuration)", "Single model (faster, not the evaluated page configuration)"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cpu":
    torch.set_num_threads(max(1, os.cpu_count() or 1))
STATE = {"bundle": None, "error": None, "examples": []}
OUT_DIR = os.path.join(tempfile.gettempdir(), "hand_demo_outputs")      # downloads; purged after an hour


def out_dir():
    os.makedirs(OUT_DIR, exist_ok=True)
    now = time.time()
    for d in os.listdir(OUT_DIR):
        p = os.path.join(OUT_DIR, d)
        if now - os.path.getmtime(p) > 3600:
            shutil.rmtree(p, ignore_errors=True)
    return tempfile.mkdtemp(dir=OUT_DIR)


def bundle():
    if STATE["bundle"] is None and STATE["error"] is None:
        try:
            STATE["bundle"] = Bundle()
            ex = STATE["bundle"].json("examples/examples.json")
            for e in ex["examples"]:
                e["path"] = STATE["bundle"].path(f"examples/{e['file']}")
            STATE["examples"], STATE["examples_license"] = ex["examples"], ex["license"]
        except BundleError as e:
            STATE["error"] = str(e)
    return STATE["bundle"]


# ------------------------------------------------------------------ static content

def intro_md():
    links = " · ".join(f"[{k}]({v})" for k, v in LINKS.items())
    return f"""
<div class="hd-hero">
<div class="hd-kicker">Research demo</div>
<h1>HAND</h1>
<p class="hd-sub">{TITLE}</p>
<p>HAND reads handwritten documents at several scales, from a single text line to three facing pages. This demo runs
the <b>reconstructed and extended HAND implementation</b> described in our paper: HAND recognizers read each text line,
and a factorised document stage (line localisation, learned reading order and page splitting) turns paragraphs and
pages into lines. Everything you see is computed live by the released models.</p>
<p class="hd-links">{links}</p>
</div>"""


def about_md():
    man = STATE["bundle"].manifest if STATE["bundle"] else None
    rows = []
    for c, v in registry.CORPORA.items():
        lv = ", ".join(LEVEL_LABEL[l] for l in registry.levels(c, man))
        resc = ("yes" if "rescored" in registry.decodings(c, man) else
                "not adopted" if not v["rescoring"] else "not included in the published models")
        ml = v["model_license"]
        rows.append(f"| {v['title']} | {v['language']} | {v['script']} | {lv} | {resc} | {ml['weights']}"
                    f"{'' if ml['commercial_use'] else ' (non-commercial)'} |")
    res = []
    for c, v in registry.CORPORA.items():
        for l, r in v["reported"].items():
            g = r.get("greedy"); s = r.get("rescored")
            res.append(f"| {v['title']} | {LEVEL_LABEL[l]} | {g[0]:.2f} / {g[1]:.2f} | "
                       + (f"{s[0]:.2f} / {s[1]:.2f}" if s else "not adopted") + " |")
    return f"""
### What runs in this demo

| Term | Meaning here |
|---|---|
| **Original HAND architecture** | The end-to-end design of our earlier preprint: one encoder–decoder that reads a whole document, text and layout, as one sequence. |
| **Reconstructed and extended HAND implementation** | That architecture fully specified and trained (5.98 M parameters: five-block encoder, six-layer decoder with memory-augmented and sparse cross-attention, MSAP module). |
| **Deployed inference pipeline** | HAND recognizers read **text lines**; a separate factorised stage finds the lines, orders them and splits multi-page images. End-to-end page decoding was less accurate than this stage and is not deployed. |
| **Optional N-best rescoring** | Beam search over the recognizer ensemble proposes 16 hypotheses per line; character / word n-gram and ByT5 language models of each corpus' training text rescore them with weights frozen on validation data. It replaces the mT5 post-correction of the preprint, which could not be reproduced. |

**Layout output.** Line boxes, reading order and region types (body, annotation, page number; READ 2016 pages only) are
predicted by the factorised stage, not by the HAND decoder. Page splits of double and triple images come from a
gutter rule. No confidence scores are shown: the models' scores are not calibrated probabilities.

### Supported configurations

| Corpus | Language | Script | Levels | Rescoring | Model licence |
|---|---|---|---|---|---|
{chr(10).join(rows)}

The models read the specific scripts and document domains they were trained on. They are **not** general-purpose
multilingual handwriting recognizers: other languages, scripts, printed text or very different layouts are outside
what they have seen. Page levels are offered for READ 2016 only, the one corpus on which they were trained and
validated. KHATT paragraphs in this work are line images stacked vertically, and the localiser transferred poorly to
the KHATT test forms; read KHATT paragraph results with care.

### Reported results (test split, CER / WER in %)

| Corpus | Level | Standard | With rescoring |
|---|---|---|---|
{chr(10).join(res)}

Copied from the manuscript (six-model ensemble for READ 2016, two-model ensembles otherwise). Rescored values come from
an additional, disclosed test evaluation. The demo itself never evaluates on any test set.

### Input
Images are processed at **150 dpi**, the resolution of every training set. Set the scan resolution of your image so it
can be rescaled (a typical flatbed scan is 300 dpi; PDFs are rendered at 150 dpi). Double- and triple-page images must
show two or three pages side by side.

### Licences
The code is Apache-2.0 (files derived from DAN: CeCILL-C). The **READ 2016 models are Apache-2.0 and may be used
commercially**. The RIMES, IAM and KHATT models are trained on datasets whose terms allow **non-commercial research use
only**; their weights are released under CC BY-NC 4.0 and cannot be licensed for commercial use. Each download records the
licence of the model that produced it.

### Data
Ready examples are READ 2016 **validation** images (CC BY 4.0, A. H. Toselli, V. Romero, M. Villegas, E. Vidal, J. A. Sánchez,
[Zenodo 10.5281/zenodo.1297399](https://doi.org/10.5281/zenodo.1297399)); their reference transcriptions are shown for
comparison only and are never given to the models. RIMES, IAM and KHATT images may not be redistributed, so there are
no ready examples for French, English or Arabic; upload your own document instead. Uploaded files and generated
downloads sit in the server's temporary cache only while you use them and are deleted automatically within an hour;
the demo keeps no other record of them.
"""


CSS = """
.hd-hero{padding:18px 22px;border-radius:14px;background:linear-gradient(135deg,#0f2a44 0%,#1f4f7a 60%,#2d6a8f 100%);color:#f3f7fb}
.hd-hero h1{margin:2px 0 0;font-size:2.4em;letter-spacing:.04em;color:#fff}
.hd-hero .hd-sub{margin:2px 0 10px;font-size:1.02em;opacity:.92;color:#dce8f3}
.hd-hero p{color:#e8f0f7}.hd-hero a{color:#ffd58a}
.hd-kicker{text-transform:uppercase;font-size:.75em;letter-spacing:.14em;opacity:.8}
.hd-result{font-size:1.02em;line-height:1.5}
.hd-line{display:flex;gap:10px;align-items:flex-start;padding:4px 0;border-bottom:1px solid rgba(127,127,127,.15)}
.hd-newblock{margin-top:10px}
.hd-num{min-width:2.2em;text-align:right;opacity:.55;font-variant-numeric:tabular-nums}
.hd-reg{font-size:.72em;padding:1px 7px;border-radius:9px;color:#fff;white-space:nowrap;margin-top:3px}
.hd-body{background:#1f6fd1}.hd-annotation{background:#e07b00}.hd-page_number{background:#2a9d4b}
.hd-text{flex:1;unicode-bidi:isolate}.hd-text[dir=rtl]{text-align:right;font-size:1.12em}
.hd-greedy{font-size:.85em;opacity:.7;text-decoration:line-through;text-decoration-thickness:1px}
.hd-page{margin:12px 0 2px;font-weight:600;opacity:.8}
.hd-empty{opacity:.7;padding:8px}
.hd-meta{font-size:.92em}
"""


# ------------------------------------------------------------------ callbacks

def corpus_changed(corpus_label):
    c = LABEL_CORPUS[corpus_label]
    b = bundle()
    man = b.manifest if b else None
    lv = [LEVEL_LABEL[l] for l in registry.levels(c, man)]
    decs = [DEC_STD] + ([DEC_RESC] if "rescored" in registry.decodings(c, man) else [])
    note = registry.CORPORA[c].get("rescoring_note") if len(decs) == 1 else None
    info = registry.CORPORA[c]
    lic = info["model_license"]
    md = (f"**{info['title']}** — {info['language']}, {info['script']}. {info['domain']}.  \n"
          + (f"*Model licence:* {lic['weights']} — commercial use allowed." if lic["commercial_use"] else
             f"*Model licence:* {lic['weights']} — **non-commercial research use only** (dataset terms).")
          + (f"  \n*Rescoring:* {note}" if note else "")
          + (f"  \n*Note:* {info['paragraph_note']}" if info.get("paragraph_note") else ""))
    return (gr.update(choices=lv, value=lv[0]), gr.update(choices=decs, value=DEC_STD), md)


def model_changed(model_label, corpus_label):
    c = LABEL_CORPUS[corpus_label]
    if model_label == MOD_ONE:
        return gr.update(choices=[DEC_STD], value=DEC_STD)
    b = bundle()
    decs = [DEC_STD] + ([DEC_RESC] if "rescored" in registry.decodings(c, b.manifest if b else None) else [])
    return gr.update(choices=decs)


def file_changed(f):
    if f is None:
        return gr.update(maximum=1, value=1, visible=False), None
    try:
        n = page_count(f)
        rgb, _ = load(f, 0, 150)                      # preview only; no rescaling
    except InputError as e:
        gr.Warning(str(e))
        return gr.update(maximum=1, value=1, visible=False), None
    return gr.update(maximum=max(1, n), value=1, visible=n > 1), rgb


def upload_dpi(f):
    """A user upload: take the scan resolution from the file's dpi tag when it has a plausible one."""
    from PIL import Image
    try:
        tag = Image.open(f).info.get("dpi") if f and not f.lower().endswith(".pdf") else None
    except Exception:  # noqa: BLE001
        tag = None
    d = round(float(tag[0])) if tag and 100 <= float(tag[0]) <= 1200 else 150
    return d, ""


def example_selected(evt: gr.SelectData):
    ex = STATE["examples"][evt.index]
    ref = (f'<div class="hd-ref"><b>Reference transcription</b> (READ 2016 validation, for comparison only; '
           f'never given to the model)<pre style="white-space:pre-wrap">{html.escape(ex["reference"])}</pre></div>')
    lv = LEVEL_LABEL[ex["level"]]
    return (ex["path"], CORPUS_LABEL["READ"], gr.update(choices=[LEVEL_LABEL[l] for l in registry.levels("READ")], value=lv),
            150, ref)


def run(f, page, dpi, corpus_label, level_label, model_label, dec_label, progress=gr.Progress()):
    empty = (None, "", gr.update(value="", visible=False), gr.update(value="", visible=False), "", None)
    if STATE["error"] or bundle() is None:
        raise gr.Error(f"Models are not available: {STATE['error']}")
    if f is None:
        raise gr.Error("Upload a document or choose a ready example first.")
    corpus, level = LABEL_CORPUS[corpus_label], LABEL_LEVEL[level_label]
    decoding = "rescored" if dec_label == DEC_RESC else "greedy"
    ensemble = model_label != MOD_ONE
    try:
        registry.check(corpus, level, decoding, STATE["bundle"].manifest)
        if decoding == "rescored" and not ensemble:
            raise registry.UnsupportedConfiguration("rescoring weights were fitted for the ensemble's N-best lists; "
                                                    "choose the ensemble to rescore")
        rgb, info = load(f, int(page or 1) - 1, float(dpi) if dpi else None)
        progress(0.1, desc="Loading models (first use downloads them)")
        system = get_system(corpus, bundle=STATE["bundle"], device=DEVICE, ensemble=ensemble)
        if decoding == "rescored":
            progress(0.2, desc="Loading the rescorer")
            system.load_rescorer()
        progress(0.35, desc=f"Reading the {LEVEL_LABEL[level].lower()} on {DEVICE.upper()}")
        t0 = time.time()
        res = system.recognize(rgb, level, decoding)
        res.timings["wall_s"] = round(time.time() - t0, 2)
    except (InputError, registry.UnsupportedConfiguration) as e:
        raise gr.Error(str(e))
    except BundleError as e:
        raise gr.Error(f"Model files are not available: {e}")
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        raise gr.Error("The GPU ran out of memory for this image; try a smaller image or a lower level.")
    except Exception as e:  # noqa: BLE001 - report the failure instead of a blank page
        traceback.print_exc()
        raise gr.Error(f"Recognition failed: {type(e).__name__}: {e}")
    rtl = res.direction == "rtl"
    stem = f"hand_{corpus}_{level}_{decoding}"
    files = write_files(rgb, res, stem=stem, extra={"input": info, "model_license": registry.CORPORA[corpus]["model_license"]},
                        out_dir=out_dir())
    std = res.greedy_text if decoding == "rescored" else res.text
    n_changed = sum(l.rescored for l in res.lines)
    meta = (f"<div class='hd-meta'><b>{registry.CORPORA[corpus]['title']}</b> · {LEVEL_LABEL[level]} · "
            f"{'ensemble of ' + str(len(res.models['recognizers'])) if ensemble else 'single model'} · "
            f"{'N-best rescoring' if decoding == 'rescored' else 'greedy decoding'} · {res.device.upper()} · "
            f"{res.timings['wall_s']} s · {len(res.lines)} line{'s' if len(res.lines) != 1 else ''}"
            + (f" · {len(res.page_splits) + 1} pages" if res.page_splits else "")
            + (f" · rescoring changed {n_changed} line{'s' if n_changed != 1 else ''}" if decoding == "rescored" else "")
            + (f" · input {info['source_dpi']} dpi → 150 dpi" if info.get("scale", 1) != 1 else "")
            + "".join(f"<br>⚠ {html.escape(w)}" for w in res.warnings) + "</div>")
    return (annotate(rgb, res), to_html(res),
            gr.update(value=std, visible=True, rtl=rtl, label="Standard recognition (greedy)"),
            gr.update(value=res.text if decoding == "rescored" else "", visible=decoding == "rescored", rtl=rtl,
                      label="With N-best rescoring"),
            meta, [files["txt"], files["json"], files["png"]])


# ------------------------------------------------------------------ layout

def build():
    b = bundle()
    corpora = [CORPUS_LABEL[c] for c in registry.CORPORA if b is None or c in b.systems]
    with gr.Blocks(title="HAND — handwritten document recognition", delete_cache=(1800, 3600)) as demo:
        gr.HTML(intro_md())
        if STATE["error"]:
            gr.Markdown(f"> **Models unavailable.** {STATE['error']}")
        with gr.Tab("Recognize"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=4, min_width=320):
                    gr.Markdown("#### 1 · Choose a ready example or upload a document")
                    gal = gr.Gallery(value=[(e["path"], f"READ · {LEVEL_LABEL[e['level']]}") for e in STATE["examples"]],
                                     columns=5, height=150, allow_preview=False, label="Ready examples (READ 2016, German)",
                                     show_label=True)
                    f = gr.File(label="Document (PNG, JPEG, TIFF or PDF)", file_types=[".png", ".jpg", ".jpeg", ".tif",
                                                                                      ".tiff", ".pdf", ".bmp", ".webp"],
                                type="filepath")
                    preview = gr.Image(label="Preview", interactive=False, height=260)
                    with gr.Row():
                        page = gr.Number(label="Page / frame", value=1, precision=0, minimum=1, visible=False)
                        dpi = gr.Number(label="Scan resolution (dpi)", value=150, precision=0, minimum=50, maximum=1200,
                                        info="150 for the examples; typically 300 for flatbed scans")
                    gr.Markdown("#### 2 · Choose the model")
                    corpus = gr.Dropdown(corpora, value=corpora[0], label="Language · dataset")
                    lv0, dec0, md0 = corpus_changed(corpora[0])
                    corpus_md = gr.Markdown(md0)
                    level = gr.Radio(lv0["choices"], value=lv0["value"], label="Document level")
                    model = gr.Radio([MOD_ENS, MOD_ONE], value=MOD_ONE if DEVICE == "cpu" else MOD_ENS, label="Recognizer",
                                     info="On CPU the single model is the default; the ensemble is the evaluated, "
                                          "more accurate configuration and is needed for rescoring.")
                    dec = gr.Radio(dec0["choices"], value=DEC_STD, label="Decoding",
                                   info="Rescoring needs the ensemble.")
                    go = gr.Button("Run HAND", variant="primary", size="lg")
                    gr.Markdown(f"<small>Running on **{DEVICE.upper()}**. "
                                + ("On this CPU host a page with the ensemble takes about a minute, and N-best "
                                   "rescoring about two minutes per paragraph (pages: ten minutes or more); "
                                   "the single model and the line level are fastest." if DEVICE == "cpu" else "")
                                + "</small>")
                with gr.Column(scale=6, min_width=360):
                    meta = gr.HTML()
                    with gr.Tabs():
                        with gr.Tab("Transcription"):
                            out_html = gr.HTML()
                        with gr.Tab("Detected lines"):
                            out_img = gr.Image(label="Line boxes in reading order (colour = predicted region type)",
                                               interactive=False)
                            gr.Markdown(" · ".join(f"<span class='hd-reg hd-{k}'>{v}</span>" for k, v in REGION_LABELS.items())
                                        + " · <span class='hd-reg' style='background:#c81e3c'>line</span> (paragraph level)")
                        with gr.Tab("Compare"):
                            with gr.Row():
                                out_std = gr.Textbox(label="Standard recognition (greedy)", lines=14, visible=False,
                                                     buttons=["copy"])
                                out_resc = gr.Textbox(label="With N-best rescoring", lines=14, visible=False,
                                                      buttons=["copy"])
                    ref = gr.HTML()
                    files = gr.File(label="Downloads: text, JSON (lines, boxes, metadata), annotated image",
                                    file_count="multiple", interactive=False)
        with gr.Tab("About the system"):
            gr.Markdown(about_md())
        corpus.change(corpus_changed, corpus, [level, dec, corpus_md])
        model.change(model_changed, [model, corpus], dec)
        f.change(file_changed, f, [page, preview])
        page.change(lambda f_, p: (load(f_, int(p) - 1, 150)[0] if f_ else None), [f, page], preview)
        gal.select(example_selected, None, [f, corpus, level, dpi, ref])
        f.upload(upload_dpi, f, [dpi, ref])
        go.click(run, [f, page, dpi, corpus, level, model, dec], [out_img, out_html, out_std, out_resc, meta, files])
        demo.load(corpus_changed, corpus, [level, dec, corpus_md])
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 7860)))
    ap.add_argument("--host", default=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"))
    a = ap.parse_args()
    demo = build()
    allowed = [os.path.realpath(STATE["bundle"].root)] if STATE["bundle"] else []      # example images
    demo.queue(default_concurrency_limit=1, max_size=16).launch(
        server_name=a.host, server_port=a.port, share=a.share, css=CSS, theme=gr.themes.Soft(primary_hue="blue"),
        allowed_paths=allowed)


if __name__ == "__main__":
    main()
