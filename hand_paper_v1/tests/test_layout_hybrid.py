"""D-047: hybrid layout stream (R3E structure + factorised text). CPU only, made-up strings."""
from hand_paper_v1.analysis.layout_hybrid import assign, parse_stream
from hand_paper_v1.analysis.layout_stream import serialize, strip_tokens

R3E = "ⓟⓝ7Ⓝⓢⓐalpha notⒶⓑbravo line one\nbravo line twoⒷⓈⓢⓑcharlie onlyⒷⓈⓅ"


def test_parse_regular_stream():
    r = parse_stream(R3E)
    assert [(x["type"], x["section"]) for x in r] == [("page_number", -1), ("annotation", 0), ("body", 0), ("body", 1)]
    assert r[2]["lines"] == ["bravo line one", "bravo line two"]


def test_parse_malformed_stream():
    # unclosed body, region outside a section, stray text, missing page tokens
    r = parse_stream("ⓢⓑfoo bar\nbaz quxⓑsecond regionⓈⓐoutsideⒶ stray")
    assert [(x["type"], x["section"]) for x in r] == [("body", 0), ("body", 0), ("annotation", 1), ("body", 2)]
    assert r[0]["lines"] == ["foo bar", "baz qux"] and r[3]["lines"] == ["stray"]


def test_assign_exact_noisy_and_unmatched():
    regs = parse_stream(R3E)
    f = ["7", "alpha nut", "bravo line one", "bravo lime two", "zzzzzzzzzz", "charlie onl"]
    y = [10, 50, 50, 70, 80, 120]
    reg, n = assign(f, y, regs, 0.4)
    assert n == 5
    assert reg == [0, 1, 2, 2, 2, 3]                     # "zzz…" -> nearest matched neighbour (preceding on a tie)


def test_assign_one_to_one_duplicates_tie_break_by_position():
    regs = [{"type": "body", "section": 0, "lines": ["same"]}, {"type": "body", "section": 1, "lines": ["same"]}]
    reg, n = assign(["same", "same"], [10, 90], regs, 0.3)
    assert n == 2 and reg == [0, 1]
    reg, _ = assign(["same", "same"], [90, 10], regs, 0.3)   # factorised order reversed vertically
    assert reg == [1, 0]


def test_threshold_rejects_and_nothing_matched():
    regs = parse_stream(R3E)
    reg, n = assign(["qqqq"], [5], regs, 0.3)
    assert reg is None and n == 0
    assert assign([], [], regs, 0.3) == ([], 0)


def test_serialised_hybrid_drops_empty_regions():
    regs = parse_stream(R3E)
    f = ["7", "bravo line one", "charlie only"]           # no annotation line predicted
    reg, _ = assign(f, [0, 1, 2], regs, 0.3)
    T, L, B = [], [], []
    for k, r in enumerate(regs):
        for t, rk in zip(f, reg):
            if rk == k:
                T.append(t); L.append((r["type"], r["section"])); B.append(k)
    s, sc = serialize(T, L, B)
    assert s == "ⓟⓝ7Ⓝⓢⓑbravo line oneⒷⓈⓢⓑcharlie onlyⒷⓈⓅ"
    assert strip_tokens(s) == "7bravo line onecharlie only" and len(sc) == len(s)
