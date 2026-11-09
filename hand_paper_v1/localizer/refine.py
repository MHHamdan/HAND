"""Region-aware merge splitting.

A box of the base localiser that contains >= 2 boxes of the region-aware localiser (each overlapping >= 60 % of its
own height with the base box and >= 80 % of its own width inside it) is replaced by those region-aware boxes. Every
other base box is kept. Predictions only. This targets cross-region (annotation + body) and stacked body merges,
without any global morphological merge.
"""


def inside(q, p):
    h = q["bottom"] - q["top"]
    w = q["right"] - q["left"]
    vo = min(p["bottom"], q["bottom"]) - max(p["top"], q["top"])
    ho = min(p["right"], q["right"]) - max(p["left"], q["left"])
    return h > 0 and w > 0 and vo >= 0.6 * h and ho >= 0.8 * w


def split_with_region(pl0, pl1):
    out = []
    used = set()
    for p in pl0:
        sub = [k for k, q in enumerate(pl1) if k not in used and inside(q, p)]
        if len(sub) >= 2:
            out += [{k2: v for k2, v in pl1[k].items() if k2 != "region"} for k in sub]
            used |= set(sub)
        else:
            out.append(p)
    return sorted(out, key=lambda b: ((b["top"] + b["bottom"]) / 2, b["left"]))
