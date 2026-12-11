"""Load configs/arxiv_v1_read2016.yaml (or a D-048 per-corpus config): every leaf must carry a provenance tag.

    cfg, prov = load_config(path)      # cfg: plain values; prov: {"a.b.c": {provenance, reason, ...}}
    python -m hand_paper_v1.config [CONFIG]   # validate and write <config>.provenance.json (default READ 2016)
"""
import hashlib
import json
import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT = os.path.join(ROOT, "configs", "arxiv_v1_read2016.yaml")
TAGS = {"PAPER", "FIGURE", "RECONSTRUCTED_WITH_EVIDENCE", "RECONSTRUCTED_WITH_ASSUMPTION", "CITATION_DEFAULT",
        "REPOSITORY_PRIOR", "ASSUMPTION", "ASSUMPTION_SELECTED_ON_VALIDATION",
        "PAPER_EQUATION_CORRECTED_FOR_INTENDED_SEMANTICS", "RESOURCE_MISSING", "EXPLORATORY_DEVIATION", "PAPER_AMBIGUITY",
        "RECONSTRUCTION_DEVIATION"}


def _is_leaf(node):
    return isinstance(node, dict) and "value" in node


def _walk(node, prefix, values, prov):
    for key, child in node.items():
        name = f"{prefix}.{key}" if prefix else key
        if _is_leaf(child):
            tag = child.get("provenance")
            if tag not in TAGS:
                raise ValueError(f"{name}: provenance {tag!r} is not one of {sorted(TAGS)}")
            if not child.get("reason"):
                raise ValueError(f"{name}: a reason is required")
            values[key] = child["value"]
            prov[name] = {k: v for k, v in child.items() if k != "value"} | {"value": child["value"]}
        elif isinstance(child, dict):
            values[key] = {}
            _walk(child, name, values[key], prov)
        else:
            raise ValueError(f"{name}: untagged value {child!r}")


def load_config(path=DEFAULT, overrides=None):
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    values, prov = {}, {}
    _walk(raw, "", values, prov)
    for dotted, v in (overrides or {}).items():
        node = values
        *parents, last = dotted.split(".")
        for p in parents:
            node = node[p]
        assert last in node, dotted
        node[last] = v
    return values, prov


def config_sha256(path=DEFAULT):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


ABLATIONS = {
    "disable_msap": {"msap.enabled": False},
    "disable_memory_attn": {"attention.use_memory": False},
    "disable_sparse_attn": {"attention.use_sparse": False},
    "disable_feature_fusion": {"fusion.enabled": False},
    "disable_complexity_gating": {"msap.complexity_gating": False},
    "no_synthetic": {"curriculum.p_synthetic": {l: 0.0 for l in ("line", "paragraph", "single_page", "double_page",
                                                                  "triple_page")}},
    "no_augmentation": {"curriculum.augmentation": None},
    "disable_advanced_encoder": {"encoder.use_gated_dsconv": False, "encoder.use_octave": False,
                                 "encoder.use_se": False, "encoder.use_gated_conv": False},
}


def add_ablation_args(parser):
    """--disable-msap, --disable-memory-attn, ... (Table VIII switches)."""
    for name in ABLATIONS:
        parser.add_argument("--" + name.replace("_", "-"), action="store_true")


def ablation_overrides(args):
    out = {}
    for name, ov in ABLATIONS.items():
        if getattr(args, name, False):
            out.update(ov)
    return out


def main():
    import sys
    path = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT   # D-048: per-corpus configs
    _, prov = load_config(path)
    out = path.replace(".yaml", ".provenance.json")
    counts = {}
    for v in prov.values():
        counts[v["provenance"]] = counts.get(v["provenance"], 0) + 1
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"config": os.path.relpath(path, ROOT), "config_sha256": config_sha256(path),
                   "counts": dict(sorted(counts.items())), "entries": prov}, f, indent=1, ensure_ascii=False)
    print(json.dumps(dict(sorted(counts.items())), indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()

