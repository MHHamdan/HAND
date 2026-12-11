"""Model capability registry: which corpus / level / decoding combinations the released systems support.

The static capabilities (`registry.json`) are combined with the bundle manifest (which files exist); a combination is
offered only if both say so. Nothing here loads a model.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REGISTRY = json.load(open(os.path.join(HERE, "registry.json"), encoding="utf-8"))
CORPORA = REGISTRY["corpora"]
LEVELS = REGISTRY["levels"]
PAGE_LEVELS = ("single_page", "double_page", "triple_page")
DECODINGS = ("greedy", "rescored")
WORKING_DPI = REGISTRY["working_dpi"]


class UnsupportedConfiguration(ValueError):
    pass


def corpus_info(corpus):
    if corpus not in CORPORA:
        raise UnsupportedConfiguration(f"unknown corpus {corpus!r}; supported: {', '.join(CORPORA)}")
    return CORPORA[corpus]


def levels(corpus, manifest=None):
    lv = list(corpus_info(corpus)["levels"])
    if manifest is not None:
        sysd = manifest["systems"].get(corpus)
        if sysd is None:
            return []
        if "page" not in sysd:
            lv = [l for l in lv if l not in PAGE_LEVELS]
    return lv


def decodings(corpus, manifest=None):
    ok = corpus_info(corpus)["rescoring"]
    if manifest is not None:
        ok = ok and "rescorer" in manifest["systems"].get(corpus, {})
    return ["greedy", "rescored"] if ok else ["greedy"]


def check(corpus, level, decoding, manifest=None):
    """Raise UnsupportedConfiguration unless (corpus, level, decoding) is a released, validated configuration."""
    info = corpus_info(corpus)
    if level not in LEVELS:
        raise UnsupportedConfiguration(f"unknown level {level!r}")
    if level not in levels(corpus, manifest):
        raise UnsupportedConfiguration(f"{info['title']}: the {LEVELS[level]['label'].lower()} level is not supported "
                                       f"(validated levels: {', '.join(LEVELS[l]['label'] for l in levels(corpus, manifest))})")
    if decoding not in DECODINGS:
        raise UnsupportedConfiguration(f"unknown decoding {decoding!r}")
    if decoding not in decodings(corpus, manifest):
        why = info.get("rescoring_note") or ("its rescorer is not in this model bundle (it is built from the corpus' "
                                             "training transcriptions, which may not be redistributed)")
        raise UnsupportedConfiguration(f"{info['title']}: N-best rescoring is not available: {why}")


def matrix(manifest=None):
    """[(corpus, level, [decodings])] of every supported configuration."""
    return [(c, l, decodings(c, manifest)) for c in CORPORA for l in levels(c, manifest)]
