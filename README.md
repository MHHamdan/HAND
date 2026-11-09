# HAND — handwritten document recognition on READ 2016

Code for HAND ([arXiv:2412.18981](https://arxiv.org/abs/2412.18981)) on the READ 2016 dataset: the line recognizer, the
factorised paragraph and page system (line localiser + independent line recognition + learned reading order), the double-
and triple-page extension, and the post-processing modules (mT5 correction, recognizer N-best rescoring, language-model
rescoring).

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Tested with Python 3.11, CUDA 12.8.

## Data

1. Download READ 2016 (ICFHR 2016 competition on handwritten text recognition on the READ dataset) and place it as

   ```
   raw_READ2016/PublicData/Training/{*.JPG, page/*.xml}
   raw_READ2016/PublicData/Validation/{*.JPG, page/*.xml}
   raw_READ2016/Test-ICFHR-2016/{*.JPG, page/*.xml}
   ```

2. Build the formatted line, paragraph, page, double-page and triple-page sets:

   ```bash
   python -m hand_v2.data.format_read_dan_splits --levels page double_page paragraph triple_page
   ```

3. Fonts for synthetic pre-training:
   - DAN's READ 2016 fonts: `bash scripts/setup_dan_fonts.sh` (downloads from the official sources; verified by
     `scripts/verify_dan_fonts.py`);
   - Google Fonts snapshot `google/fonts@8e770576e5d7ec186e201886f8ee8a3964998bc2`, cloned locally, with
     `export HAND_GOOGLE_FONTS=/path/to/google-fonts`. The selected files are listed in
     `experiments/arxiv_v1_reconstruction/fonts/google_fonts_20240503_manifest.json`.

Split manifests used by the code are in `experiments/*/manifests` and `experiments/*/splits`. Run outputs are written
under `outputs/` and `experiments/` and are git-ignored.

## Configuration

`configs/arxiv_v1_read2016.yaml` holds every hyper-parameter with a provenance tag (`PAPER`, `RECONSTRUCTED_WITH_EVIDENCE`,
`RECONSTRUCTED_WITH_ASSUMPTION`, `ASSUMPTION`, `RESOURCE_MISSING`). `python -m hand_paper_v1.config` validates it.

## Usage

```bash
# CTC encoder pre-training (real + synthetic lines)
python -m hand_paper_v1.training.ctc_pretrain --run-name ctc_s0 --steps 150000 --p-synthetic 0.5 \
    --set 'encoder.block_channels=[32,64,96,128,128]'

# line recognizer (curriculum trainer, line level)
python -m hand_paper_v1.training.run_curriculum --run-name line_s0 --levels line \
    --init-ctc experiments/arxiv_v1_reconstruction/ctc/ctc_s0/best.pt --set 'curriculum.aug_preset="line"'

# line localiser on full pages
python -m hand_paper_v1.localizer.train --name loc_s0 --data pages --classes merged --steps 20000 \
    --in-scale 1.0 --core-frac 0.35 --sep-weight 4
python -m hand_paper_v1.localizer.reading_order --fit

# single page / paragraph evaluation of the factorised system
python -m hand_paper_v1.analysis.page_factorized --split valid --name page_eval --localizer LOC1.pt,LOC2.pt,LOC3.pt \
    --thr 0.8 --order learned_blocks --line-cap 0.95,15
python -m hand_paper_v1.analysis.factorized_pipeline --split valid --name para_eval --localizer LOC.pt --line-ckpts LINE.pt

# double / triple pages (page split + per-page system)
python -m hand_paper_v1.analysis.double_page --split double_valid --name double_eval
python -m hand_paper_v1.analysis.double_page --split triple_valid --name triple_eval --modes O1,O2,T3A,T3B

# post-processing (out-of-fold correction pairs, mT5 correction, N-best and LM rescoring)
python -m hand_paper_v1.postprocess.mt5_recovery pairs --name oofc
python -m hand_paper_v1.postprocess.mt5_recovery train --pairs oofc --name t2 --input-mode nbest \
    --stage1-epochs 3 --stage1-lr 3e-4 --epochs 30
python -m hand_paper_v1.postprocess.mt5_tune combine --run t2
python -m hand_paper_v1.postprocess.lm_rescore cands --tag lm && python -m hand_paper_v1.postprocess.lm_rescore select --tag lm
```

Tests: `python -m pytest hand_paper_v1/tests -q`.

## Licence

MIT for the original code (`LICENSE`). Files derived from DAN (Denis Coquenet, Université de Rouen Normandie / INSA Rouen /
LITIS) remain under CeCILL-C (`licenses/LICENSE-CeCILL-C.md`); they are listed in `NOTICE.md`.
