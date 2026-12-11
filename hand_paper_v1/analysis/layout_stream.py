"""Layout-token stream of the factorised page system (validation only).

The fixed system (localiser -> learned reading order -> independent line OCR) already assigns every ordered line a
region class (page number / annotation / body), a block (localizer/reading_order.order.last_blocks) and a section
(order.last_layout). This module serialises exactly those assignments with the READ 2016 reference grammar
(formatted/READ_2016_page_sem_dan/labels.pkl):

    ⓟ (ⓝ text Ⓝ)* (ⓢ (ⓐ text Ⓐ)* (ⓑ text Ⓑ)? Ⓢ)* Ⓟ

one region per block, lines of a block joined by "\\n", nothing between regions (the references have no separator
around layout tokens). Removing the layout tokens gives back the plain text prediction character for character.
No retraining, no new thresholds: a section's annotation lines form one annotation block (as in the default order),
so a section never gets more than one ⓐ region; every predicted page-number line is its own ⓝ region.

Confidences: per character the ensemble's per-symbol confidence (line_ensemble.ensemble_decode.want_scores: mean over
the recognizers of the softmax probability of the emitted symbol); a "\\n" gets the mean of its line; a layout token
gets the mean of the characters of the region it opens / closes (page and section tokens: of everything they
contain); 1.0 where a region is empty.
"""
import numpy as np

PAGE, NUM, SEC, ANN, BODY = "ⓟⓅ", "ⓝⓃ", "ⓢⓈ", "ⓐⒶ", "ⓑⒷ"
REGION_TOK = {"page_number": NUM, "annotation": ANN, "body": BODY}


def _mean(xs):
    return float(np.mean(xs)) if len(xs) else 1.0


def serialize(texts, layout, blocks, scores=None):
    """texts: ordered line texts; layout: (region, section id) per line (section -1 for page numbers);
    blocks: block id per line; scores: per line a list of per-character confidences (len == len(text)) or None.
    Returns (stream, per-character confidences of the stream)."""
    assert len(texts) == len(layout) == len(blocks)
    scores = scores if scores is not None else [None] * len(texts)
    scores = [list(s) if s is not None and len(s) == len(t) else [1.0] * len(t) for t, s in zip(texts, scores)]
    # group consecutive lines of one block into regions
    regions = []                                        # (region, section, [line indices])
    for i, (lay, b) in enumerate(zip(layout, blocks)):
        if regions and blocks[regions[-1][2][-1]] == b:
            regions[-1][2].append(i)
        else:
            regions.append((lay[0], lay[1], [i]))
    page_chars, page_sc = [], []                        # assembled inside ⓟ…Ⓟ
    sec_open, sec_start = None, None

    def close_section():
        c = _mean(page_sc[sec_start + 1:])
        page_sc[sec_start] = c
        page_chars.append(SEC[1]); page_sc.append(c)

    for reg, sec, idx in regions:
        body, bsc = "", []
        for k, i in enumerate(idx):
            if k:
                body += "\n"; bsc.append(_mean(scores[idx[k - 1]]))
            body += texts[i]; bsc += scores[i]
        tok = REGION_TOK[reg]
        if reg == "page_number":
            if sec_open is not None:
                close_section(); sec_open = None
        elif sec != sec_open:
            if sec_open is not None:
                close_section()
            sec_open, sec_start = sec, len(page_chars)
            page_chars.append(SEC[0]); page_sc.append(1.0)   # filled when the section closes
        c = _mean(bsc)
        page_chars += [tok[0]] + list(body) + [tok[1]]
        page_sc += [c] + bsc + [c]
    if sec_open is not None:
        close_section()
    c = _mean(page_sc)
    stream = PAGE[0] + "".join(page_chars) + PAGE[1]
    return stream, [c] + page_sc + [c]


def strip_tokens(s):
    return "".join(ch for ch in s if ch not in PAGE + NUM + SEC + ANN + BODY)


def oracle_stream(ref, line_texts, line_scores=None):
    """GT-structure stream: the reference's own layout tokens and line breaks with reference line k replaced by
    line_texts[k] (OCR of the GT box of that line, None/missing -> empty). Mode A / O1 reference only."""
    toks = PAGE + NUM + SEC + ANN + BODY
    out, sc, k, cur = [], [], 0, False
    line_scores = line_scores or [None] * len(line_texts)

    def emit_line():
        nonlocal k
        t = line_texts[k] if k < len(line_texts) and line_texts[k] is not None else ""
        s = line_scores[k] if k < len(line_scores) and line_scores[k] is not None and len(line_scores[k]) == len(t) \
            else [1.0] * len(t)
        out.extend(t); sc.extend(s); k += 1

    for ch in ref:
        if ch in toks or ch == "\n":
            if cur:
                emit_line(); cur = False
            out.append(ch); sc.append(None)
        else:
            cur = True
    if cur:
        emit_line()
    # token / newline confidences: page-level mean of the line characters
    g = _mean([x for x in sc if x is not None])
    return "".join(out), [g if x is None else x for x in sc]


# ---------------------------------------------------------------------------------------------------------------
# Alternative section-structure rules for the layout stream, selected on page_dev only.
# They re-arrange the SAME predicted lines / OCR texts / confidences into a layout stream; the plain text prediction
# (and its metrics) is never touched. Rule names:
#   frozen            (default) reading_order.order exactly (start classifier .predict, annotation -> nearest section)
#   clf@T             start classifier with P(start) >= T, default annotation assignment
#   anchor            a section starts at the first body line and at the body line level with each annotation block;
#                     an annotation block belongs to the section it anchors
#   anchor+clf@T      union of the anchor cuts and the classifier cuts at T, anchor assignment
#   anchor|clf        page level: anchor if the page has a predicted annotation, else the default rule
#   <rule>+pn         page-number repair: if no line is classified page number, the topmost line becomes the page
#                     number when its OCR text has 1-4 alphanumerics including a digit
# Constants are scale-relative and fixed a priori: annotation lines form one block while the vertical gap to the previous
# annotation line is <= the median annotation line height; an annotation block anchors at the first body line whose
# centre is >= block top - 0.5 x median body line height.
# ---------------------------------------------------------------------------------------------------------------
import re as _re


def relayout(lines, texts, scores, W, H, rule, model=None):
    """lines: predicted boxes (top/bottom/left/right), texts / scores aligned with them.
    Returns (texts, scores, layout, blocks) in the rule's reading order, ready for serialize()."""
    from hand_paper_v1.localizer.reading_order import MODES, load, region_features, start_features, y
    model = model or load()
    n = len(lines)
    if n == 0:
        return [], [], [], []
    scores = scores if scores is not None else [None] * n
    pn_fix = rule.endswith("+pn")
    base = rule[:-3] if pn_fix else rule
    modes = [MODES[k] for k in model["region"].predict(region_features(lines, W, H))]
    if pn_fix and "page_number" not in modes:
        top = min(range(n), key=lambda i: y(lines[i]))
        t = _re.sub(r"\W", "", texts[top])
        if 0 < len(t) <= 4 and any(c.isdigit() for c in t):
            modes[top] = "page_number"
    yi = lambda i: y(lines[i])
    pn = sorted([i for i in range(n) if modes[i] == "page_number"], key=yi)
    an = sorted([i for i in range(n) if modes[i] == "annotation"], key=yi)
    bd = sorted([i for i in range(n) if modes[i] == "body"], key=yi)
    Ls = lambda ids: [lines[i] for i in ids]
    clf_cuts, prob = set(), None
    if len(bd) >= 2:
        F = start_features(Ls(bd), Ls(an))
        clf_cuts = {k + 1 for k, s in enumerate(model["start"].predict(F)) if s}
        prob = model["start"].predict_proba(F)[:, 1]
    use_anchor = base.startswith("anchor") and (base != "anchor|clf" or bool(an))
    # annotation blocks and their anchors
    ablocks, anchors = [], []
    if use_anchor and an:
        medh_a = float(np.median([lines[i]["bottom"] - lines[i]["top"] for i in an]))
        ablocks = [[an[0]]]
        for i in an[1:]:
            if lines[i]["top"] - lines[ablocks[-1][-1]]["bottom"] > medh_a:
                ablocks.append([i])
            else:
                ablocks[-1].append(i)
        medh_b = float(np.median([lines[i]["bottom"] - lines[i]["top"] for i in bd])) if bd else 0.0
        for blk in ablocks:
            t0 = min(lines[i]["top"] for i in blk)
            anchors.append(next((k for k, b in enumerate(bd) if yi(b) >= t0 - 0.5 * medh_b), None))
    if base == "frozen" or (base == "anchor|clf" and not an):
        cuts = clf_cuts
    elif base.startswith("clf@"):
        T = float(base[4:])
        cuts = {k + 1 for k, p in enumerate(prob) if p >= T} if prob is not None else set()
    elif base == "anchor" or base == "anchor|clf":
        cuts = {k for k in anchors if k}
    elif base.startswith("anchor+clf@"):
        T = float(base[len("anchor+clf@"):])
        cuts = {k for k in anchors if k} | ({k + 1 for k, p in enumerate(prob) if p >= T} if prob is not None else set())
    else:
        raise ValueError(rule)
    secs = []
    for k, b in enumerate(bd):
        if k == 0 or k in cuts:
            secs.append([])
        secs[-1].append(b)
    assign = {k: [] for k in range(len(secs))}
    if secs and an:
        if use_anchor:
            start_of = {}
            for s_k, s in enumerate(secs):
                start_of[bd.index(s[0])] = s_k
            for blk, k in zip(ablocks, anchors):
                s_k = len(secs) - 1 if k is None else max(v for st, v in start_of.items() if st <= k)
                assign[s_k] += blk
            for s_k in assign:
                assign[s_k] = sorted(assign[s_k], key=yi)
        else:                                          # default nearest-section rule (reading_order.order)
            for a_ in an:
                la = lines[a_]
                k = min(range(len(secs)), key=lambda k: 0 if lines[secs[k][0]]["top"] - 40 <= la["top"] <= lines[secs[k][-1]]["bottom"]
                        else 1 + min(abs(la["top"] - lines[secs[k][0]]["top"]), abs(la["top"] - lines[secs[k][-1]]["bottom"])))
                assign[k].append(a_)
    out, blocks, layout = list(pn), list(range(len(pn))), [("page_number", -1)] * len(pn)
    b_id = len(pn)
    for k, s in enumerate(secs):
        if assign[k]:
            out += assign[k]; blocks += [b_id] * len(assign[k]); b_id += 1
            layout += [("annotation", k)] * len(assign[k])
        out += s; blocks += [b_id] * len(s); b_id += 1
        layout += [("body", k)] * len(s)
    if not secs:
        out += an; blocks += [b_id] * len(an); layout += [("annotation", 0)] * len(an)
    return [texts[i] for i in out], [scores[i] for i in out], layout, blocks
