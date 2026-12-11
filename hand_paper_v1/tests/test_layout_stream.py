"""Layout-token serialisation of the factorised page system (CPU only, synthetic page)."""
from hand_paper_v1.analysis.layout_stream import oracle_stream, serialize, strip_tokens
from hand_paper_v1.metrics.layout import layout_metrics

# page number; section 0 = one annotation block (2 lines) + body (2 lines); section 1 = body only (1 line)
TEXTS = ["42", "note one", "note two", "body text a", "body text b", "next section"]
LAYOUT = [("page_number", -1), ("annotation", 0), ("annotation", 0), ("body", 0), ("body", 0), ("body", 1)]
BLOCKS = [0, 1, 1, 2, 2, 3]
EXPECTED = ("ⓟⓝ42Ⓝⓢⓐnote one\nnote twoⒶⓑbody text a\nbody text bⒷⓈⓢⓑnext sectionⒷⓈⓅ")


def test_serialize_exact_string():
    s, sc = serialize(TEXTS, LAYOUT, BLOCKS)
    assert s == EXPECTED
    assert len(sc) == len(s) and all(x == 1.0 for x in sc)


def test_strip_gives_frozen_text_join():
    s, _ = serialize(TEXTS, LAYOUT, BLOCKS)
    frozen = ""                                          # page_factorized learned_blocks join rule
    for k, t in enumerate(TEXTS):
        frozen += ("" if k == 0 else ("\n" if BLOCKS[k] == BLOCKS[k - 1] else "")) + t
    assert strip_tokens(s) == frozen


def test_scores_follow_characters_and_regions():
    sc_in = [[0.5] * len(t) for t in TEXTS]
    s, sc = serialize(TEXTS, LAYOUT, BLOCKS, sc_in)
    assert len(sc) == len(s) and all(abs(x - 0.5) < 1e-12 for x in sc)


def test_annotation_only_and_empty_page():
    s, _ = serialize(["a", "b"], [("annotation", 0)] * 2, [0, 0])
    assert s == "ⓟⓢⓐa\nbⒶⓈⓅ"
    assert serialize([], [], [])[0] == "ⓟⓅ"


def test_metrics_against_itself():
    s, sc = serialize(TEXTS, LAYOUT, BLOCKS)
    m = layout_metrics([s], [s], [sc])
    assert m["loer_raw"] == 0 and m["loer_repaired"] == 0
    assert abs(m["map_cer_raw"] - 1.0) < 1e-12 and abs(m["map_cer_repaired"] - 1.0) < 1e-12
    assert m["layout_repair_ops"] == 0


def test_oracle_stream_keeps_reference_structure():
    o, sc = oracle_stream(EXPECTED, TEXTS)
    assert o == EXPECTED and len(sc) == len(o)
    o2, _ = oracle_stream(EXPECTED, ["42", None] + TEXTS[2:])
    assert o2 == EXPECTED.replace("note one", "")


def test_relayout_frozen_reproduces_reading_order():
    """relayout('frozen') == localizer.reading_order.order on page_dev GT boxes (CPU; needs the fitted pickle)."""
    import os
    import pytest
    from PIL import Image
    from hand_paper_v1.analysis.layout_stream import relayout
    from hand_paper_v1.localizer import reading_order as R
    if not os.path.exists(R.MODEL):
        pytest.skip("reading_order.pkl not available")
    from hand_paper_v1.localizer.pages import page_items
    m = R.load()
    for it in page_items("page_dev")[:10]:
        W, H = Image.open(it["image"]).size
        lines = [{q: l[q] for q in ("top", "bottom", "left", "right")} for l in it["lines"]]
        texts = [l["text"] for l in it["lines"]]
        o, _ = R.order(lines, W, H, m)
        pos = {id(b): k for k, b in enumerate(lines)}
        ref = serialize([texts[pos[id(b)]] for b in o], R.order.last_layout, R.order.last_blocks)[0]
        t, s, lay, blk = relayout(lines, texts, None, W, H, "frozen", m)
        assert serialize(t, lay, blk, s)[0] == ref
        for rule in ("anchor", "anchor+clf@0.9+pn", "anchor|clf"):
            t, s, lay, blk = relayout(lines, texts, None, W, H, rule, m)
            out = serialize(t, lay, blk, s)[0]
            assert sorted(strip_tokens(out).replace("\n", "")) == sorted("".join(texts))
            assert layout_metrics([out], [out])["layout_repair_ops"] == 0
