"""CER / WER (arXiv v1 Eq. 37) under the two definitions kept side by side:

  raw   editdistance(strip_layout(pred), strip_layout(gt)) over characters / words split on whitespace
  dan   DAN's harness: hand.basic.metric_manager.format_string_for_cer / format_string_for_wer
        (whitespace runs collapsed; DAN's WER tokenisation). Generic utility, behaviour identical,
        imported read-only from hand/.
Table III's sample error rate: fraction of samples with >= 1 character edit (raw definition).
"""
import editdistance

from hand.basic.metric_manager import format_string_for_cer, format_string_for_wer

LAYOUT = set("ⓟⓝⓢⓐⓑⓅⓃⓈⒶⒷ")


def strip_layout(s):
    return "".join(c for c in s if c not in LAYOUT)


def text_metrics(preds, gts):
    acc = {"raw_char_edits": 0, "raw_chars": 0, "dan_char_edits": 0, "dan_chars": 0,
           "dan_word_edits": 0, "dan_words": 0, "samples": 0, "samples_with_error": 0}
    for p, g in zip(preds, gts):
        p, g = strip_layout(p), strip_layout(g)
        e = editdistance.eval(p, g)
        acc["raw_char_edits"] += e
        acc["raw_chars"] += len(g)
        pc, gc = format_string_for_cer(p, None), format_string_for_cer(g, None)
        acc["dan_char_edits"] += editdistance.eval(pc, gc)
        acc["dan_chars"] += len(gc)
        pw, gw = format_string_for_wer(p, None), format_string_for_wer(g, None)
        acc["dan_word_edits"] += editdistance.eval(pw, gw)
        acc["dan_words"] += len(gw)
        acc["samples"] += 1
        acc["samples_with_error"] += int(e > 0)
    acc["cer_raw"] = acc["raw_char_edits"] / max(1, acc["raw_chars"])
    acc["cer_dan"] = acc["dan_char_edits"] / max(1, acc["dan_chars"])
    acc["wer_dan"] = acc["dan_word_edits"] / max(1, acc["dan_words"])
    acc["sample_error_rate"] = acc["samples_with_error"] / max(1, acc["samples"])
    return acc
