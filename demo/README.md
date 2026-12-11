# HAND demo

An interactive Gradio app and a Colab notebook that read handwritten documents with the released HAND systems. Both
call the same inference API, [`hand_paper_v1.deploy`](../hand_paper_v1/deploy/), and hold no model code of their own.

| File | Purpose |
|---|---|
| [`app.py`](app.py) | Gradio app (local, Hugging Face Space, or launched from the notebook) |
| [`HAND_Multilingual_Demo.ipynb`](HAND_Multilingual_Demo.ipynb) | Self-contained notebook: setup, model download, examples, upload, inference, rescoring, downloads |
| [`requirements.txt`](requirements.txt) | Runtime dependencies at the versions the systems were validated with |
| [`build_space.py`](build_space.py), [`SPACE_README.md`](SPACE_README.md) | Assemble the Hugging Face Space from this repository |

## Run locally

```bash
pip install -r demo/requirements.txt
export HAND_MODEL_REPO=<user>/<model-repo>      # the published model bundle on the Hugging Face Hub
# or: export HAND_BUNDLE=/path/to/hand_bundle   # a local copy of the bundle
python demo/app.py                              # http://127.0.0.1:7860
python demo/app.py --share                      # adds a temporary public gradio.live link
```

The first request for a language downloads that corpus' models only (READ 2016 210 MB, RIMES and IAM 54 MB, KHATT
69 MB; the rescorer adds 1.1 GB, fetched only when rescoring is first used) and checks every file against the SHA-256 in the bundle manifest.

## What the app shows

* **Transcription**: line by line in reading order, with the predicted region type on page levels (body, annotation,
  page number). Arabic is displayed right to left; the text itself is kept in logical Unicode order.
* **Detected lines**: the predicted line boxes on the image and, for double and triple pages, the predicted page splits.
* **Compare**: standard (greedy) recognition next to the N-best-rescored output, with changed lines marked.
* **Downloads**: `.txt`, `.json` (lines, boxes at 150 dpi, region types, models, decoding, timings) and the annotated
  image.

Only validated configurations are offered (`hand_paper_v1/deploy/registry.json`): page levels for READ 2016 only,
rescoring with the ensemble only, for READ 2016, and for RIMES and IAM when their rescorers are in the bundle (they
are not in the public one: they contain those corpora's training text). Model scores are not calibrated, so no confidence
values are displayed.

## Hardware

| Device | Line | Paragraph (5 lines) | Single page (23 lines) |
|---|---|---|---|
| CPU, 2 threads, single model, greedy | 0.4 s | 1.9 s | 18 s |
| CPU, 2 threads, six-model ensemble, greedy | 1.9 s | 7.7 s | 52 s |
| CPU, 2 threads, six-model ensemble, rescored | – | 128 s | – |
| GPU (RTX PRO 6000), six-model ensemble, rescored | – | 4 s | 7 s |

Measured on the READ 2016 examples, excluding the one-off model load. A free CPU Space reads lines, paragraphs and pages
with greedy decoding; rescoring needs a GPU to be practical at page level.

## Examples and data

Ready examples are READ 2016 validation images and their reference transcriptions (CC BY 4.0; A. H. Toselli, V. Romero, M. Villegas, E. Vidal, J. A. Sánchez, Zenodo [10.5281/zenodo.1297399](https://doi.org/10.5281/zenodo.1297399)). They are
stored in the model bundle, not in this repository, and the references are never given to the models. RIMES, IAM and
KHATT may not be redistributed, so those languages have no ready examples.

## Equivalence with the evaluated systems

`python -m hand_paper_v1.deploy.check_equivalence` reads validation samples through this API from the exported bundle
and compares them string for string with the outputs the frozen evaluation code produced (needs the datasets; validation
only). All eight configurations (READ paragraph, single, double, triple page with rescoring; RIMES and IAM paragraphs
with rescoring; IAM and KHATT paragraphs greedy) reproduce the frozen outputs exactly.
