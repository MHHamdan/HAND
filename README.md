# HAND: Hierarchical Attention Network for Multi-Scale Handwritten Document Recognition and Layout Analysis

HAND reads handwritten documents at five scales: a text line, a paragraph, a single page, and images of two or three
facing pages. This repository holds the **reconstructed and extended implementation** described in our paper: the HAND
recognition network fully specified and trained, a factorised document stage that lets it read paragraphs and pages,
N-best rescoring with language models, and an inference API shared by a Gradio demo and a Colab notebook. It covers
four corpora in three scripts: historical German (READ 2016), French (RIMES 2011), English (IAM) and Arabic (KHATT).

> Earlier version of the method: Hamdan, Rahiche, Cheriet, *HAND: Hierarchical Attention Network for Multi-Scale
> Handwritten Document Recognition and Layout Analysis*, preprint [arXiv:2412.18981](https://arxiv.org/abs/2412.18981)
> (not peer reviewed). The paper that this code accompanies extends it and is under review.

[![Models](https://img.shields.io/badge/%F0%9F%A4%97%20Models-MHamdan%2FHAND--models-yellow)](https://huggingface.co/MHamdan/HAND-models)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MHHamdan/HAND/blob/main/demo/HAND_Multilingual_Demo.ipynb)
[![License: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-green)](LICENSE)

## Demo

| | |
|---|---|
| Live app | Not hosted yet. Launch it free from the Colab notebook (its last section prints a public `gradio.live` link) or run `python demo/app.py` |
| Notebook | [Open in Colab](https://colab.research.google.com/github/MHHamdan/HAND/blob/main/demo/HAND_Multilingual_Demo.ipynb) · [`demo/HAND_Multilingual_Demo.ipynb`](demo/HAND_Multilingual_Demo.ipynb) |
| Model weights | [huggingface.co/MHamdan/HAND-models](https://huggingface.co/MHamdan/HAND-models) |
| Run the app yourself | [`demo/app.py`](demo/app.py), see [`demo/README.md`](demo/README.md) |

Both read your own scans (PNG, JPEG, TIFF, PDF) or READ 2016 validation examples, show the detected lines on the image,
the transcription in reading order (right to left for Arabic), standard and rescored output side by side, and export
`.txt`, `.json` and an annotated image.

## What is implemented

| Term | Meaning in this repository |
|---|---|
| Original HAND architecture | The end-to-end design of the preprint: one encoder–decoder reads a document, text and layout, as one sequence. |
| Reconstructed and extended HAND implementation | That architecture with every unspecified quantity fixed and every inconsistency resolved (`hand_paper_v1/models/`, `configs/`): five-block encoder (gated depth-wise separable, octave, squeeze-and-excitation and gated convolutions), six-layer decoder whose cross-attention combines a memory-augmented and a sparse branch over three encoder levels, MSAP module; 5,984,660 parameters. |
| Deployed inference pipeline | HAND recognizers (an ensemble of six for READ 2016, two for the other corpora) read **text lines**. A line localiser ensemble finds the lines; a learned reading order (READ 2016 pages) assigns region types and order; double and triple pages are first split at the gutters. End-to-end decoding of paragraphs and pages with this architecture was less accurate and is not deployed. |
| Optional N-best rescoring | Ensemble beam search (16 hypotheses per line) rescored with character / word Kneser–Ney n-gram models and a ByT5-small language model of each corpus' training lines, with weights fitted on validation and frozen. It replaces the mT5 post-correction of the preprint, which could not be reproduced. |

Layout output (line boxes, reading order, region types, page splits) comes from the factorised stage, not from the
HAND decoder.

```
image ──► line localiser ensemble ──► reading order / page split ──► line crops ──► HAND ensemble ──► text
                                                                                    └─► N-best + LMs (optional)
```

## Supported languages and levels

| Corpus | Language | Script | Line | Paragraph | Single / double / triple page | Rescoring |
|---|---|---|:-:|:-:|:-:|:-:|
| READ 2016 | German (1470–1805) | Latin, Kurrent | ✓ | ✓ | ✓ | ✓ |
| RIMES 2011 | French | Latin | ✓ | ✓ | – | ✓¹ |
| IAM (RWTH split) | English | Latin | ✓ | ✓ | – | ✓¹ |
| KHATT | Arabic | Arabic (right to left) | ✓ | ✓ | – | not adopted |

¹ The RIMES and IAM rescorers are built from those corpora's training transcriptions, which their terms do not allow
us to redistribute; they are not in the public model bundle. With the datasets, `final_pp` rebuilds them.

The registry `hand_paper_v1/deploy/registry.json` lists exactly these configurations, intersected with what the model
bundle contains; the API refuses anything else.
The models know the scripts and document domains they were trained on; they are not general-purpose multilingual
recognizers. KHATT paragraph images in this work are the dataset's line images stacked vertically.

## Results

Test split, CER / WER in %, from the paper. READ 2016: six-model ensemble; other corpora: two-model ensembles.
Paragraphs and pages are read by the factorised stage. Rescored values come from an additional, disclosed test
evaluation with the weights frozen on validation.

| Corpus | Level | Standard (greedy) | With N-best rescoring | Preprint (arXiv:2412.18981) |
|---|---|---|---|---|
| READ 2016 | Line | 2.83 / 12.07 | **2.63** / 11.22 | 2.71 / 10.98 |
| READ 2016 | Paragraph | 3.47 / 13.91 | **3.26** / 12.69 | 3.18 / 12.55 |
| READ 2016 | Single page | 4.18 / 14.73 | **3.92** / 13.70 | 3.41 / 13.79 |
| READ 2016 | Double page | 4.20 / 14.66 | **3.99** / 13.71 | 3.46 / 13.58 |
| READ 2016 | Triple page | 4.19 / 14.65 | **3.94** / 13.56 | 3.52 / 13.82 |
| RIMES 2011 | Line | 2.72 / 7.21 | **2.44** / 6.09 | – |
| RIMES 2011 | Paragraph | 2.72 / 7.26 | **2.33** / 5.80 | – |
| IAM (RWTH) | Line | 5.20 / 15.42 | **4.36** / 13.07 | – |
| IAM (RWTH) | Paragraph | 6.29 / 17.54 | **5.15** / 14.91 | – |
| KHATT | Line | 8.28 / 13.20 | – | – |
| KHATT | Paragraph | 10.49 / 15.85 | – | – |

The preprint column gives the values reported there (HAND without post-correction; its triple-page partition,
112/15/15, differs from ours, 116/16/16). They were not reproduced at page level: even with rescoring the reconstruction
stays 0.42–0.53 pp above them. A single HAND model reads READ 2016 test lines at 3.65 / 14.85. With ground-truth line boxes the same
recognizers read READ paragraphs and pages at 2.73–2.78 % CER, so most of the remaining page-level error comes from
line localisation. On single pages, structure from an end-to-end HAND page model combined with text from the factorised
stage gives a layout ordering error rate (LOER) of 12.68 % on validation, far above the preprint's 3.24 % on test; we
make no layout claim beyond this.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pip install -r demo/requirements.txt      # inference API, demo and notebook extras
```

Tested with Python 3.11, PyTorch 2.9.1, CUDA 12.8; inference also runs on CPU.

## Inference

The models are distributed as a **bundle**: per corpus, the recognizers and localisers as `safetensors` with JSON
configs, the charset, the reading-order model (READ 2016), the rescorer (weights, ByT5 model, training lines for the
n-gram models) and READ 2016 validation examples, with a manifest of SHA-256 checksums. Only the files of the corpus you
use are downloaded.

```bash
export HAND_MODEL_REPO=MHamdan/HAND-models      # Hugging Face model repository of the bundle
# or: export HAND_BUNDLE=/path/to/bundle       # local copy
```

```python
from hand_paper_v1.deploy.pipeline import get_system
from hand_paper_v1.deploy.preprocess import load
from hand_paper_v1.deploy.export import write_files

rgb, info = load("scan.jpg", dpi=300)            # rescaled to the 150-dpi working resolution
system = get_system("READ")                      # or "RIMES", "IAM", "KHATT"; GPU when available
result = system.recognize(rgb, "single_page", decoding="rescored")
print(result.text)                               # reading order; blank lines between blocks / pages
for line in result.lines:
    print(line.page, line.region, line.box, line.text)
write_files(rgb, result, stem="scan")            # scan.txt, scan.json, scan_annotated.png
```

Levels: `line`, `paragraph`, `single_page`, `double_page`, `triple_page`. Decodings: `greedy`, `rescored`.
`get_system(..., ensemble=False)` uses one recognizer (faster on CPU; not the evaluated configuration, no rescoring).

**Equivalence.** `python -m hand_paper_v1.deploy.check_equivalence` (needs the datasets) reads validation samples
through this API and compares them, string for string, with the outputs of the evaluation code; every configuration
reproduces them exactly. Tests: `python -m pytest hand_paper_v1/tests -q` (`HAND_BUNDLE` enables the model tests).

## Reproducibility

* **Configurations**: `configs/arxiv_v1_{read2016,rimes2011,iam_rwth,khatt}.yaml` hold every hyper-parameter with a
  provenance tag (`PAPER`, `RECONSTRUCTED_WITH_EVIDENCE`, `RECONSTRUCTED_WITH_ASSUMPTION`, `ASSUMPTION`,
  `RESOURCE_MISSING`); `python -m hand_paper_v1.config` validates them.
* **Preprocessing**: all images at 150 dpi (300-dpi scans halved with bilinear resampling, as the dataset formatters
  do); per-corpus mean / std normalisation stored with each recognizer; line crops extend 24 px to the right of the
  localised box on READ 2016, 0 px elsewhere.
* **Decoding**: greedy ensemble decoding averages the log-softmax of the models at every step; line caps on page levels
  (`ceil(0.95 W_f) + 15` symbols). Localiser thresholds: READ paragraphs 0.8, READ pages 0.7, RIMES / IAM 0.9, KHATT 0.7.
* **Rescoring**: `hand_paper_v1/postprocess/final_pp.py` (N-best generation, ByT5 training, weight selection by
  grouped cross-validation on validation lines, application inside the frozen pipelines).
* **Test access**: the evaluators refuse a test split unless `HAND_FINAL_TEST` names a freeze record
  (`hand_paper_v1/analysis/final_test.py`).

### Data

1. READ 2016 (*HTR Dataset ICFHR 2016*, Toselli, Romero, Villegas, Vidal, Sánchez), CC BY 4.0, [Zenodo 10.5281/zenodo.1297399](https://doi.org/10.5281/zenodo.1297399):

   ```
   raw_READ2016/PublicData/Training/{*.JPG, page/*.xml}
   raw_READ2016/PublicData/Validation/{*.JPG, page/*.xml}
   raw_READ2016/Test-ICFHR-2016/{*.JPG, page/*.xml}
   ```

   ```bash
   python -m hand_v2.data.format_read_dan_splits --levels page double_page paragraph triple_page
   ```

2. RIMES 2011, IAM and KHATT are distributed by their owners after registration. Format them with the formatters in
   `hand/Datasets/dataset_formatters/` into `formatted/{RIMES,IAM,KHATT}_*`; the splits used (sample ids only) are in
   `data/{RIMES_2011,IAM_RWTH,KHATT}/splits/`, and `python -m hand_paper_v1.datasets.corpora --dataset <name>` checks
   them.

3. Fonts for synthetic pre-training: DAN's READ 2016 fonts (`bash scripts/setup_dan_fonts.sh`, verified by
   `scripts/verify_dan_fonts.py`) and the Google Fonts snapshot `google/fonts@8e770576e5d7ec186e201886f8ee8a3964998bc2`
   (`export HAND_GOOGLE_FONTS=/path/to/google-fonts`; files listed in `experiments/arxiv_v1_reconstruction/fonts/`).

### Training and evaluation

```bash
# CTC encoder pre-training (real + synthetic lines), then the line recognizer
python -m hand_paper_v1.training.ctc_pretrain --run-name ctc_s0 --steps 150000 --p-synthetic 0.5 \
    --set 'encoder.block_channels=[32,64,96,128,128]'
python -m hand_paper_v1.training.run_curriculum --run-name line_s0 --levels line \
    --init-ctc experiments/arxiv_v1_reconstruction/ctc/ctc_s0/best.pt --set 'curriculum.aug_preset="line"'
# other corpora: --config configs/arxiv_v1_rimes2011.yaml (iam_rwth, khatt)

# line localiser on full pages (part synthetic pages), reading order
python -m hand_paper_v1.localizer.train --name loc_s0 --data pages --classes merged --steps 20000 \
    --in-scale 1.0 --core-frac 0.35 --sep-weight 4 --p-syn 0.25
python -m hand_paper_v1.localizer.reading_order --fit

# factorised evaluation: paragraph, single page, double / triple page
python -m hand_paper_v1.analysis.factorized_pipeline --split valid --name para --localizer LOC.pt --line-ckpts LINE.pt
python -m hand_paper_v1.analysis.page_factorized --split valid --name page --localizer L1.pt,L2.pt,L3.pt \
    --thr 0.7 --order learned_blocks --line-cap 0.95,15
python -m hand_paper_v1.analysis.double_page --split double_valid --name double
python -m hand_paper_v1.analysis.double_page --split triple_valid --name triple --modes O1,O2,T3A,T3B

# N-best rescoring (per corpus: N-best lists, ByT5 LM, weight selection, application to a level)
python -m hand_paper_v1.postprocess.final_pp nbest --corpus READ
python -m hand_paper_v1.postprocess.final_pp byt5_train --corpus READ
python -m hand_paper_v1.postprocess.final_pp byt5_score --corpus READ
python -m hand_paper_v1.postprocess.final_pp select --corpus READ
python -m hand_paper_v1.postprocess.final_pp pipeline --corpus READ --target paragraph
```

`final_pp` reads the frozen system definitions from freeze records that are not part of this repository; with your own
checkpoints, adapt `FREEZE` in that file. The mT5 post-correction study is kept in `hand_paper_v1/postprocess/mt5_*.py`.

## Model checkpoints

| Corpus | Recognizers | Localisers | Rescorer | Bundle size |
|---|---|---|---|---|
| READ 2016 | 6 HAND models | 3 (paragraphs, thr 0.8) + 6 (pages, thr 0.7), reading-order model | ByT5-small + n-gram text | 210 MB + 1.1 GB |
| RIMES 2011 | 2 | 1 (thr 0.9) | not published (training text) | 54 MB |
| IAM (RWTH) | 2 | 1 (thr 0.9) | not published (training text) | 54 MB |
| KHATT | 2 | 3 (thr 0.7) | – | 69 MB |

Each `safetensors` file is the frozen evaluated checkpoint, converted without change (tensor-by-tensor identical); the
manifest records the SHA-256 of both the exported file and its source checkpoint.

## Citation

The paper this code accompanies is under review; until it appears, please cite the preprint:

```bibtex
@misc{hamdan2024hand,
  author       = {Hamdan, Mohammed and Rahiche, Abderrahmane and Cheriet, Mohamed},
  title        = {{HAND}: Hierarchical Attention Network for Multi-Scale Handwritten Document Recognition and Layout Analysis},
  howpublished = {arXiv preprint arXiv:2412.18981},
  year         = {2024}
}
```

## Licences and limitations

| Component | Licence | Commercial use |
|---|---|---|
| Code (this repository) | Apache-2.0; DAN-derived files listed in `NOTICE.md`: CeCILL-C | yes |
| READ 2016 models (recognizers, localisers, reading order, ByT5 rescorer) | Apache-2.0 | yes |
| READ 2016 examples and training lines in the model repository | CC BY 4.0 (credit A. H. Toselli, V. Romero, M. Villegas, E. Vidal, J. A. Sánchez, *HTR Dataset ICFHR 2016*, Zenodo 10.5281/zenodo.1297399) | yes, with attribution |
| RIMES 2011, IAM, KHATT models | CC BY-NC 4.0 | **no**: their training data is licensed for non-commercial research only, so no commercial rights can be granted |

* **Datasets** are not redistributed here. RIMES, IAM and KHATT are available from their owners under their own terms.
  For commercial French, English or Arabic recognition, the models would need retraining on data licensed for
  commercial use; the training code in this repository supports that (`configs/`, `hand_paper_v1/datasets/corpora.py`).
* **Rescoring** is published for READ 2016 only: the RIMES and IAM rescorers contain those corpora's training text.
* **Dependencies** of the inference path are permissively licensed (BSD, MIT, Apache-2.0, MPL-2.0 for tqdm); the
  GPL-licensed `Levenshtein` package is needed only for some research scripts (`requirements.txt`), not for inference
  (`demo/requirements.txt`).
* **Scope**: four corpora and their domains; page levels for READ 2016 only; no calibrated confidence scores; the
  layout is predicted by the factorised stage, and its quality is far below the preprint's reported layout values.
