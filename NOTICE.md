# NOTICE

HAND
Copyright 2024-2026 Mohammed Hamdan

The original code of this repository is licensed under the Apache License, Version 2.0 (`LICENSE`).


This repository uses code by **Denis Coquenet** (DAN, Faster-DAN, VerticalAttentionOCR), distributed under the
**CeCILL-C** licence (`licenses/LICENSE-CeCILL-C.md`).

> Copyright Université de Rouen Normandie (1), INSA Rouen (2), tutelles du laboratoire LITIS (1 et 2).
> Contributor: Denis Coquenet. Upstream: <https://github.com/FactoDeepLearning/DAN>,
> <https://github.com/FactoDeepLearning/VerticalAttentionOCR>.

Files in this repository derived from that code keep their CeCILL-C headers and remain governed by CeCILL-C; the Apache-2.0
`LICENSE` applies to the rest. Derived files:

- `hand/basic/__init__.py`
- `hand/basic/metric_manager.py`
- `hand/basic/post_pocessing_layout.py`
- `hand/basic/transforms.py`
- `hand/basic/utils.py`
- `hand/Datasets/dataset_formatters/generic_dataset_formatter.py`
- `hand/Datasets/dataset_formatters/__init__.py`
- `hand/Datasets/dataset_formatters/read2016_formatter.py`
- `hand/Datasets/dataset_formatters/rimes_formatter.py`
- `hand/Datasets/dataset_formatters/utils_dataset.py`
- `hand/Datasets/__init__.py`
- `hand_v2/data/format_read_dan_splits.py`
- `hand_v2/metrics/layout_metrics.py` (`str_to_graph_read` / `str_to_graph_rimes`: ports of DAN's `basic/metric_manager.py`)
