"""Tests of the deployed inference API (hand_paper_v1.deploy).

Tests that need the released models run when HAND_BUNDLE points at a model bundle and are skipped otherwise. They use
the bundle's READ 2016 validation examples and synthetic images only; no dataset split is read.

    HAND_BUNDLE=/path/to/bundle pytest hand_paper_v1/tests/test_deploy.py -q
"""
import json
import os

import numpy as np
import pytest
import torch
from PIL import Image

from hand_paper_v1.deploy import registry
from hand_paper_v1.deploy.pipeline import Line, Result, evaluated, readable

BUNDLE = os.environ.get("HAND_BUNDLE")
needs_bundle = pytest.mark.skipif(not BUNDLE, reason="HAND_BUNDLE not set")
DEVICE = os.environ.get("HAND_TEST_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------ registry

def test_registry_levels():
    assert registry.levels("READ") == ["line", "paragraph", "single_page", "double_page", "triple_page"]
    for c in ("RIMES", "IAM", "KHATT"):
        assert registry.levels(c) == ["line", "paragraph"], c


def test_registry_rescoring_only_where_adopted():
    assert registry.decodings("READ") == ["greedy", "rescored"]
    assert registry.decodings("KHATT") == ["greedy"]


@pytest.mark.parametrize("corpus,level,decoding", [("KHATT", "single_page", "greedy"), ("IAM", "triple_page", "greedy"),
                                                   ("KHATT", "line", "rescored"), ("READ", "word", "greedy"),
                                                   ("XX", "line", "greedy"), ("READ", "line", "beam")])
def test_registry_rejects_unsupported(corpus, level, decoding):
    with pytest.raises(registry.UnsupportedConfiguration):
        registry.check(corpus, level, decoding)


def test_registry_manifest_restricts():
    man = {"systems": {"READ": {"recognizers": ["a"], "paragraph": {}}}}           # no page system, no rescorer
    assert registry.levels("READ", man) == ["line", "paragraph"]
    assert registry.decodings("READ", man) == ["greedy"]
    assert registry.levels("IAM", man) == []


def test_registry_numbers_are_the_papers():
    r = registry.CORPORA["READ"]["reported"]
    assert r["line"]["rescored"] == [2.63, 11.22] and r["triple_page"]["greedy"] == [4.19, 14.65]
    assert "rescored" not in registry.CORPORA["KHATT"]["reported"]["line"]


# ------------------------------------------------------------------ joining rules / layout reconstruction

def _lines():
    return [Line("1", page=0, block=0), Line("a", page=0, block=1), Line("b", page=0, block=1),
            Line("c", page=1, block=2), Line("d", page=1, block=3)]


def test_evaluated_join_matches_frozen_rule():
    assert evaluated(_lines(), "single_page") == "1a\nbcd"          # newline within a block, nothing across
    assert evaluated(_lines(), "paragraph") == "1\na\nb\nc\nd"


def test_readable_join():
    assert readable(_lines(), "single_page") == "1\n\na\nb\n\nc\n\nd"


# ------------------------------------------------------------------ RTL / Unicode

def test_rtl_text_is_not_reordered():
    from hand_paper_v1.deploy.export import to_html, to_json
    s = "طفنا وسعينا مع شيخ 12"
    r = Result(corpus="KHATT", level="line", decoding="greedy", text=s, evaluated_text=s, direction="rtl",
               lines=[Line(s, box={"top": 0, "bottom": 10, "left": 0, "right": 10})])
    h = to_html(r)
    assert 'dir="rtl"' in h and "<bdi>" in h and s in h               # display direction only, string unchanged
    j = to_json(r)
    assert j["text"] == s and j["lines"][0]["text"] == s and j["metadata"]["text_order"] == "logical Unicode order"
    assert json.loads(json.dumps(j, ensure_ascii=False))["text"] == s


# ------------------------------------------------------------------ rescoring LM (frozen code, no GPL import)

def test_frozen_knlm_matches_lm_rescore():
    import sys
    from hand_paper_v1.deploy.rescore import frozen_knlm
    texts = ["vnd die Erkhaūffūng", "der Statt Bozen", "Priuilegium die bewonūng", "vnd der"]
    K = frozen_knlm()
    pytest.importorskip("Levenshtein")
    from hand_paper_v1.postprocess.lm_rescore import KNLM
    for n, data, q in [(7, texts, "die Statt"), (2, [t.split() for t in texts], ["vnd", "die", "Bozen"])]:
        assert K(data, n).logprob(q) == KNLM(data, n).logprob(q)


def test_frozen_gutter_split_matches_double_page():
    pytest.importorskip("Levenshtein")
    import hand_paper_v1.analysis.double_page as dp
    from hand_paper_v1.deploy.frozen import load
    g = load("hand_paper_v1.analysis.double_page", ["GUTTER_BAND", "TRIPLE_WIDTH", "gutter_split", "gutter_split3"])
    rng = np.random.RandomState(0)
    x = (rng.rand(120, 2400, 3) * 255).astype(np.uint8)
    assert g["gutter_split"](x) == dp.gutter_split(x)
    x = (rng.rand(120, 3600, 3) * 255).astype(np.uint8)
    assert g["gutter_split3"](x) == dp.gutter_split3(x)


def test_inference_path_has_no_gpl_import():
    import subprocess
    import sys
    code = ("import sys, numpy as np; import hand_paper_v1.deploy.pipeline as p, hand_paper_v1.deploy.export; "
            "from hand_paper_v1.deploy.rescore import frozen_knlm; frozen_knlm(); "
            "from hand_paper_v1.deploy.frozen import load; "
            "load('hand_paper_v1.analysis.double_page', ['GUTTER_BAND', 'TRIPLE_WIDTH', 'gutter_split', 'gutter_split3']); "
            "import hand_paper_v1.localizer.reading_order, hand_paper_v1.analysis.factorized_pipeline, "
            "hand_paper_v1.analysis.line_ensemble, hand_paper_v1.datasets.read2016; "
            "print('Levenshtein' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "False"


# ------------------------------------------------------------------ input handling

def test_inputs(tmp_path):
    from hand_paper_v1.deploy import preprocess as pp
    a = (np.random.RandomState(0).rand(300, 600, 3) * 255).astype(np.uint8)
    Image.fromarray(a).save(tmp_path / "x.png")
    rgb, info = pp.load(str(tmp_path / "x.png"), dpi=300)
    assert rgb.shape == (150, 300, 3) and info["scale"] == 0.5
    rgb, _ = pp.load(str(tmp_path / "x.png"))
    assert rgb.shape == (300, 600, 3)
    Image.fromarray(a).save(tmp_path / "x.tif", dpi=(300, 300))
    assert pp.load(str(tmp_path / "x.tif"))[0].shape == (150, 300, 3)  # dpi tag honoured
    frames = [Image.fromarray(a), Image.fromarray(255 - a)]
    frames[0].save(tmp_path / "m.tif", save_all=True, append_images=frames[1:])
    assert pp.page_count(str(tmp_path / "m.tif")) == 2
    assert (pp.load(str(tmp_path / "m.tif"), page=1)[0] == 255 - a).all()
    (tmp_path / "bad.png").write_bytes(b"not an image")
    with pytest.raises(pp.InputError):
        pp.load(str(tmp_path / "bad.png"))
    (tmp_path / "x.txt").write_text("x")
    with pytest.raises(pp.InputError):
        pp.load(str(tmp_path / "x.txt"))
    with pytest.raises(pp.InputError):
        pp.validate(np.zeros((5, 5, 3), np.uint8))
    with pytest.raises(pp.InputError):
        pp.validate(np.zeros((100, 9000, 3), np.uint8), "single_page")


def test_pdf_input(tmp_path):
    pytest.importorskip("pypdfium2")
    from hand_paper_v1.deploy import preprocess as pp
    a = np.full((200, 400, 3), 255, np.uint8)
    a[80:120, 50:350] = 0
    Image.fromarray(a).save(tmp_path / "d.pdf", resolution=150)
    assert pp.page_count(str(tmp_path / "d.pdf")) == 1
    rgb, info = pp.load(str(tmp_path / "d.pdf"))
    assert info["source"] == "pdf" and abs(rgb.shape[1] - 400) <= 2
    with pytest.raises(pp.InputError):
        pp.load(str(tmp_path / "d.pdf"), page=3)


# ------------------------------------------------------------------ device selection / bundle failures

def test_device_selection():
    from hand_paper_v1.deploy.assets import BundleError, default_device
    assert default_device("cpu").type == "cpu"
    if torch.cuda.is_available():
        assert default_device(None).type == "cuda"
    else:
        assert default_device(None).type == "cpu"
        with pytest.raises(BundleError):
            default_device("cuda")


def test_missing_bundle(tmp_path, monkeypatch):
    from hand_paper_v1.deploy.assets import Bundle, BundleError
    monkeypatch.delenv("HAND_BUNDLE", raising=False)
    monkeypatch.delenv("HAND_MODEL_REPO", raising=False)
    with pytest.raises(BundleError):
        Bundle()
    with pytest.raises(BundleError):
        Bundle(str(tmp_path))


@needs_bundle
def test_checksum_mismatch(tmp_path):
    import shutil
    from hand_paper_v1.deploy.assets import Bundle, BundleError
    shutil.copy(os.path.join(BUNDLE, "manifest.json"), tmp_path / "manifest.json")
    os.makedirs(tmp_path / "KHATT")
    (tmp_path / "KHATT" / "charset.json").write_text('["x"]')
    with pytest.raises(BundleError, match="checksum"):
        Bundle(str(tmp_path)).json("KHATT/charset.json")
    with pytest.raises(BundleError):
        Bundle(str(tmp_path)).path("KHATT/not_in_manifest.bin")


# ------------------------------------------------------------------ real models

@pytest.fixture(scope="module")
def bundle():
    from hand_paper_v1.deploy.assets import Bundle
    return Bundle(BUNDLE)


def _example(bundle, level):
    ex = {e["level"]: e for e in bundle.json("examples/examples.json")["examples"]}[level]
    return np.asarray(Image.open(bundle.path(f"examples/{ex['file']}")).convert("RGB"))


@needs_bundle
def test_checkpoint_loading(bundle):
    from hand_paper_v1.deploy.pipeline import HANDSystem
    for corpus in ("READ", "RIMES", "IAM", "KHATT"):
        s = HANDSystem(corpus, bundle=bundle, device=DEVICE)
        assert len(s.models) == len(bundle.systems[corpus]["recognizers"])
        n = sum(p.numel() for p in s.models[-1].parameters())
        assert 5.5e6 < n < 6.5e6, n                                       # the paper-literal HAND network: 5.98 M
        assert s.localizers["paragraph"]
        assert ("page" in s.localizers) == (corpus == "READ")


@needs_bundle
@pytest.mark.parametrize("level", ["line", "paragraph", "single_page", "double_page", "triple_page"])
def test_example_inference(bundle, level):
    from hand_paper_v1.deploy.pipeline import get_system
    s = get_system("READ", bundle=bundle, device=DEVICE)
    rgb = _example(bundle, level)
    r = s.recognize(rgb, level)
    assert r.text.strip() and r.lines
    assert len(r.page_splits) == {"double_page": 1, "triple_page": 2}.get(level, 0)
    if level in registry.PAGE_LEVELS:
        assert {l.region for l in r.lines} <= {"body", "annotation", "page_number"}
        assert sorted({l.page for l in r.lines}) == list(range(len(r.page_splits) + 1))
    for l in r.lines:
        b = l.box
        assert 0 <= b["left"] < b["right"] <= rgb.shape[1] and 0 <= b["top"] < b["bottom"] <= rgb.shape[0]
    ref = {e["level"]: e for e in bundle.json("examples/examples.json")["examples"]}[level]["reference"]
    from hand.basic.metric_manager import format_string_for_cer
    import editdistance
    f = lambda t: format_string_for_cer(t.replace("\n\n", "\n"), None)
    assert editdistance.eval(f(r.text), f(ref)) / len(f(ref)) < 0.10        # sane, not a benchmark


@needs_bundle
def test_upload_inference(bundle, tmp_path):
    """A user file at 300 dpi goes through load() and is rescaled to the working resolution."""
    from hand_paper_v1.deploy.pipeline import get_system
    from hand_paper_v1.deploy.preprocess import load
    rgb = _example(bundle, "paragraph")
    Image.fromarray(rgb).resize((rgb.shape[1] * 2, rgb.shape[0] * 2), Image.BICUBIC).save(tmp_path / "up.png")
    x, info = load(str(tmp_path / "up.png"), dpi=300)
    assert abs(x.shape[0] - rgb.shape[0]) <= 1
    r = get_system("READ", bundle=bundle, device=DEVICE).recognize(x, "paragraph")
    assert len(r.lines) >= 3


@needs_bundle
def test_blank_image_and_errors(bundle):
    from hand_paper_v1.deploy.pipeline import get_system
    from hand_paper_v1.deploy.preprocess import InputError
    s = get_system("READ", bundle=bundle, device=DEVICE)
    r = s.recognize(np.full((400, 600, 3), 255, np.uint8), "paragraph")
    assert r.lines == [] and r.warnings
    with pytest.raises(InputError):
        s.recognize(np.full((600, 2000, 3), 255, np.uint8), "triple_page")      # no valid three-page split
    with pytest.raises(registry.UnsupportedConfiguration):
        get_system("READ", bundle=bundle, device=DEVICE, ensemble=False).recognize(np.full((60, 300, 3), 255, np.uint8),
                                                                                    "line", "rescored")
    with pytest.raises(registry.UnsupportedConfiguration):
        get_system("KHATT", bundle=bundle, device=DEVICE).recognize(np.full((60, 300, 3), 255, np.uint8), "line", "rescored")


@needs_bundle
def test_rescoring(bundle):
    from hand_paper_v1.deploy.pipeline import get_system
    s = get_system("READ", bundle=bundle, device=DEVICE)
    rgb = _example(bundle, "paragraph")
    g = s.recognize(rgb, "paragraph", "greedy")
    r = s.recognize(rgb, "paragraph", "rescored")
    assert r.greedy_text == g.text                      # beam-1 inside the rescorer = the frozen greedy decoder
    assert [l.greedy_text for l in r.lines] == [l.text for l in g.lines]
    assert all(l.rescored == (l.text != l.greedy_text) for l in r.lines)
    assert r.models["rescorer"]["weights"] == bundle.systems["READ"]["rescorer"]["weights"]


@needs_bundle
def test_exports(bundle, tmp_path):
    from hand_paper_v1.deploy.export import write_files
    from hand_paper_v1.deploy.pipeline import get_system
    rgb = _example(bundle, "single_page")
    r = get_system("READ", bundle=bundle, device=DEVICE).recognize(rgb, "single_page")
    p = write_files(rgb, r, out_dir=str(tmp_path))
    assert open(p["txt"], encoding="utf-8").read().strip() == r.text.strip()
    j = json.load(open(p["json"], encoding="utf-8"))
    assert j["metadata"]["level"] == "single_page" and len(j["lines"]) == len(r.lines)
    assert j["lines"][0]["box_150dpi"] == r.lines[0].box
    assert Image.open(p["png"]).size == (rgb.shape[1], rgb.shape[0])


@needs_bundle
def test_arabic_model_output_is_logical_order(bundle):
    from hand_paper_v1.deploy.pipeline import get_system
    s = get_system("KHATT", bundle=bundle, device=DEVICE)
    assert s.direction == "rtl"
    arabic = [c for c in s.charset if "؀" <= c <= "ۿ"]
    assert len(arabic) > 30                                   # the decoder's symbols are logical-order Unicode letters
    assert not [c for c in s.charset if "ﭐ" <= c <= "﻿"]   # no presentation forms


@needs_bundle
def test_out_of_memory_fallback_keeps_output(bundle, monkeypatch):
    """A decode that runs out of GPU memory is retried with half the batch; the transcription does not change."""
    import hand_paper_v1.analysis.line_ensemble as le
    from hand_paper_v1.deploy.pipeline import HANDSystem
    s = HANDSystem("READ", bundle=bundle, device=DEVICE)
    rgb = _example(bundle, "paragraph")
    want = s.recognize(rgb, "paragraph").evaluated_text
    real, calls = le.ensemble_decode, []

    def tight(models, xs, hw, level, cap=400):
        calls.append(len(hw))
        if len(hw) > 2:
            raise torch.cuda.OutOfMemoryError("simulated")
        return real(models, xs, hw, level, cap)
    monkeypatch.setattr(le, "ensemble_decode", tight)
    s._batch = {"greedy": 8}
    assert s.recognize(rgb, "paragraph").evaluated_text == want
    assert max(calls) > 2 and s._batch["greedy"] <= 2
