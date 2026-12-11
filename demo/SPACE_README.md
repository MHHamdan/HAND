---
title: HAND Handwritten Document Recognition
emoji: 📜
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.2.0
python_version: "3.11"
app_file: app.py
pinned: false
license: other
license_name: apache-2.0-and-cecill-c
license_link: LICENSE
suggested_hardware: t4-small
short_description: Read handwritten lines, paragraphs and pages (DE, FR, EN, AR)
tags:
  - handwritten-text-recognition
  - document-layout-analysis
  - ocr
  - historical-documents
{{MODEL_REPO_LINE}}---

# HAND: handwritten document recognition

[Code (GitHub)](https://github.com/MHHamdan/HAND) · [Models](https://huggingface.co/MHamdan/HAND-models) ·
[Colab notebook](https://colab.research.google.com/github/MHHamdan/HAND/blob/main/demo/HAND_Multilingual_Demo.ipynb) · [Preprint](https://arxiv.org/abs/2412.18981)

Interactive demo of **HAND** (*Hierarchical Attention Network for Multi-Scale Handwritten Document Recognition and
Layout Analysis*), in the reconstructed and extended implementation described in our paper.

**What runs.** HAND recognizers read text lines. A factorised document stage (line localiser ensemble, learned reading
order with region types, gutter-based page split) turns paragraphs and single, double and triple pages into lines.
Optional N-best rescoring with n-gram and ByT5 language models of each corpus' training text uses the weights frozen on
validation data. All outputs are computed live by the released models.

| Corpus | Language | Levels | Rescoring |
|---|---|---|---|
| READ 2016 | German (Early Modern) | line, paragraph, single / double / triple page | yes |
| RIMES 2011 | French | line, paragraph | not in the public models¹ |
| IAM (RWTH split) | English | line, paragraph | not in the public models¹ |
| KHATT | Arabic (right to left) | line, paragraph | no (not adopted) |

¹ Built from the corpus' training transcriptions, which may not be redistributed.

The models read these specific scripts and document domains; they are not general-purpose multilingual recognizers.

**Hardware.** The Space runs on CPU or GPU. On two CPU cores, lines and paragraphs take seconds and a full page with
the six-model ensemble about a minute; N-best rescoring takes about two minutes per paragraph there (seconds on a GPU).
A GPU is recommended for pages with rescoring.

**Data.** Ready examples are READ 2016 validation images (CC BY 4.0, A. H. Toselli, V. Romero, M. Villegas, E. Vidal, J. A. Sánchez, Zenodo
[10.5281/zenodo.1297399](https://doi.org/10.5281/zenodo.1297399)). RIMES, IAM and KHATT images cannot be
redistributed, so those languages have no ready examples; upload your own document. Uploads and generated files are
deleted from the server's temporary cache within an hour.

**Licences.** Code: Apache-2.0, except the files derived from D. Coquenet's DAN code, which keep their CeCILL-C
headers (see `NOTICE.md`). Models ([MHamdan/HAND-models](https://huggingface.co/MHamdan/HAND-models)): the READ 2016
models are Apache-2.0 and may be used commercially; the RIMES, IAM and KHATT models are CC BY-NC 4.0, **non-commercial
research use only**, because their training data is licensed that way. Using this Space is free.
