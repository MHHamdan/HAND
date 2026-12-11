"""N-best rescoring of the released systems (manuscript Section "N-best rescoring"; decisions ).

The same procedure as `hand_paper_v1.postprocess.final_pp.make_rescore_decode`, with its inputs taken from the model
bundle instead of the training tree: ensemble beam search (width 16) proposes candidates, which are scored by the frozen
weight vector over (recognizer log-likelihood, character 7-gram KN LM, word bigram KN LM, OOV count, length, ByT5-small
LM, keep-greedy bonus). The n-gram LMs are built from the TRAIN transcriptions shipped in the bundle, exactly as
final_pp.build_lms builds them; the weights are the ones fitted on validation and frozen. Nothing is refitted.
"""
from collections import Counter

import numpy as np

from hand_paper_v1.postprocess.final_pp import FEATS, NB, byt5_scores, ensemble_beam, features


def frozen_knlm():
    """The KNLM class of postprocess/lm_rescore.py, compiled from its own source (deploy/frozen.py): importing that
    module would pull in the mT5 study and its GPL-licensed Levenshtein dependency."""
    from hand_paper_v1.deploy.frozen import load
    return load("hand_paper_v1.postprocess.lm_rescore", ["KNLM"])["KNLM"]


class Rescorer:
    def __init__(self, bundle, corpus, device):
        KNLM = frozen_knlm()
        sysd = bundle.systems[corpus]["rescorer"]
        ad = bundle.json(f"{corpus}/rescorer/weights.json")
        assert ad["weights"] == sysd["weights"], "bundle weights differ from the manifest"
        self.system, self.weights = ad["system"], ad["weights"]
        self.w = np.array([ad["weights"][k] for k in FEATS])
        texts = bundle.json(f"{corpus}/rescorer/train_lines.txt")
        self.lms = (KNLM(texts, 7), KNLM([t.split() for t in texts], 2), Counter(w for t in texts for w in t.split()),
                    len(texts))
        self.device = device
        self.byt5 = bundle.byt5(corpus, device) if self.w[FEATS.index("byt5")] else None

    def decode(self, models, images_per_model, image_hw, level, cap=400):
        """-> (rescored ids, beam-1 greedy ids, changed flags), one entry per crop."""
        g = ensemble_beam(models, images_per_model, image_hw, level, K=1, cap=cap)
        nb = ensemble_beam(models, images_per_model, image_hw, level, K=NB, cap=cap)
        out = []
        for gi, hs in zip(g, nb):
            gids, graw = list(gi[0][0]), gi[0][1]
            cands, ll = [tuple(gids)], [graw]
            for ids, raw, _, _ in hs:
                if tuple(ids) not in cands:
                    cands.append(tuple(ids)); ll.append(raw)
            out.append((cands, ll))
        texts = [["".join(self.charset[t] for t in c) for c in cands] for cands, _ in out]
        bys = byt5_scores(self.byt5, [t for ts in texts for t in ts], self.device) if self.byt5 is not None else None
        res, greedy, changed, k = [], [], [], 0
        for (cands, ll), ts in zip(out, texts):
            by = bys[k:k + len(ts)] if bys is not None else None
            k += len(ts)
            j = int(np.argmax(features(ts, ll, ts[0], self.lms, by) @ self.w))
            res.append(list(cands[j])); greedy.append(list(cands[0])); changed.append(j != 0)
        return res, greedy, changed
