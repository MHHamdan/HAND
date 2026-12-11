"""Result rendering and downloads: annotated image, plain text, JSON, and right-to-left aware HTML.

Text is never reordered: Arabic stays in logical (Unicode) order, the order the recognizer emits and the metrics use.
Right-to-left display is done by the viewer (HTML `dir="rtl"`, bidi isolation), not by changing the string.
"""
import html
import json
import os
import platform
import tempfile
import time

from PIL import Image, ImageDraw, ImageFont

REGION_COLORS = {"body": (31, 111, 209), "annotation": (224, 123, 0), "page_number": (42, 157, 75), None: (200, 30, 60)}
REGION_LABELS = {"body": "body", "annotation": "annotation", "page_number": "page number"}


def annotate(rgb, result, width=3):
    """Original image with the predicted line boxes (colour = predicted region type), line numbers in reading order,
    and the predicted page splits."""
    im = Image.fromarray(rgb).convert("RGB")
    d = ImageDraw.Draw(im, "RGBA")
    try:
        font = ImageFont.load_default(size=max(12, im.height // 90))
    except TypeError:
        font = ImageFont.load_default()
    for x in result.page_splits:
        d.line([(x, 0), (x, im.height)], fill=(120, 120, 120, 255), width=max(2, width))
    if result.level == "line":
        return im
    for k, l in enumerate(result.lines):
        b = l.box
        c = REGION_COLORS.get(l.region, REGION_COLORS[None])
        d.rectangle([b["left"], b["top"], b["right"], b["bottom"]], outline=c + (255,), fill=c + (28,), width=width)
        tag = str(k + 1)
        tx = b["right"] + 4 if result.direction == "rtl" else max(0, b["left"] - 4 - 9 * len(tag))
        d.text((tx, b["top"]), tag, fill=c + (255,), font=font)
    return im


def _esc(s):
    return html.escape(s or "")


def to_html(result, show_greedy=True):
    """Line-by-line transcription; region type and the rescorer's changes are marked."""
    rtl = result.direction == "rtl"
    rows = []
    for k, l in enumerate(result.lines):
        reg = REGION_LABELS.get(l.region, "")
        new_block = k == 0 or l.block != result.lines[k - 1].block or l.page != result.lines[k - 1].page
        page = (f'<div class="hd-page">Page {l.page + 1}</div>' if result.page_splits and
                (k == 0 or l.page != result.lines[k - 1].page) else "")
        mark = ""
        if show_greedy and l.greedy_text is not None and l.rescored:
            mark = (f'<div class="hd-greedy" dir="{"rtl" if rtl else "ltr"}">standard: <bdi>{_esc(l.greedy_text)}</bdi></div>')
        rows.append(f'{page}<div class="hd-line{" hd-newblock" if new_block and k else ""}">'
                    f'<span class="hd-num">{k + 1}</span>'
                    + (f'<span class="hd-reg hd-{l.region}">{reg}</span>' if reg else "")
                    + f'<div class="hd-text" dir="{"rtl" if rtl else "ltr"}"><bdi>{_esc(l.text)}</bdi>{mark}</div></div>')
    if not rows:
        rows.append('<div class="hd-empty">No text lines were detected.</div>')
    return f'<div class="hd-result">{"".join(rows)}</div>'


def metadata(result, extra=None):
    import torch
    md = {"system": "HAND (reconstructed and extended implementation) with the factorised document stage",
          "corpus": result.corpus, "level": result.level, "decoding": result.decoding, "direction": result.direction,
          "text_order": "logical Unicode order" if result.direction == "rtl" else "reading order",
          "models": result.models, "device": result.device, "timings": result.timings,
          "image_size_150dpi": result.image_size, "page_splits": result.page_splits, "warnings": result.warnings,
          "software": {"python": platform.python_version(), "torch": torch.__version__},
          "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if extra:
        md.update(extra)
    return md


def to_json(result, extra=None):
    return {"metadata": metadata(result, extra), "text": result.text, "evaluated_text": result.evaluated_text,
            "greedy_text": result.greedy_text,
            "lines": [{"index": k + 1, "page": l.page + 1, "block": l.block, "region": l.region, "box_150dpi": l.box,
                       "text": l.text, "greedy_text": l.greedy_text, "changed_by_rescoring": l.rescored}
                      for k, l in enumerate(result.lines)]}


def write_files(rgb, result, stem="hand_result", extra=None, out_dir=None):
    """Write .txt, .json and annotated .png; returns their paths."""
    out_dir = out_dir or tempfile.mkdtemp(prefix="hand_")
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    p = os.path.join(out_dir, stem + ".txt")
    with open(p, "w", encoding="utf-8") as f:
        f.write(result.text + "\n")
    paths["txt"] = p
    p = os.path.join(out_dir, stem + ".json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(to_json(result, extra), f, ensure_ascii=False, indent=1)
    paths["json"] = p
    p = os.path.join(out_dir, stem + "_annotated.png")
    annotate(rgb, result).save(p)
    paths["png"] = p
    return paths
