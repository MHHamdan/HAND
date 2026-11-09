"""
hand_paper_v1 — reconstructed implementation of arXiv:2412.18981v1 (HAND, v1, 25 Dec 2024).

PROVENANCE
  * This package is a PAPER-FAITHFUL RECONSTRUCTION written from the v1 text, equations,
    algorithms and Fig. 1. No v1-era code, configuration or checkpoint survives, so every detail the
    paper does not fix is an explicit, tagged assumption (configs/arxiv_v1_read2016.yaml). It is not the historical implementation.
  * The e14 model (hand/models/baseline: FCN_Encoder, GlobalHTADecoder) is a DAN-derived
    baseline/reference implementation (CeCILL-C, Coquenet et al.). It is NOT the v1 architecture and
    nothing here imports, modifies or initialises from it.
  * Results produced with this package are labelled ARXIV_V1_RECONSTRUCTION.
"""
