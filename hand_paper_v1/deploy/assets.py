"""Model bundle resolution, integrity checks and model construction.

A bundle is a directory with `manifest.json` and one sub-directory per corpus (written by the bundle exporter). It is
found, in order, at:
  1. the `bundle` argument / `HAND_BUNDLE` environment variable (a local directory), or
  2. a Hugging Face model repository named by `HAND_MODEL_REPO` (downloaded once into the Hugging Face cache; only the
     files of the requested corpus are fetched).
Every file is checked against the SHA-256 recorded in the manifest before it is loaded. Pickled files are never
unpickled before that check.
"""
import hashlib
import json
import os
import pickle

import torch

_VERIFIED = {}          # (path, size, mtime) -> sha256 already checked in this process


class BundleError(RuntimeError):
    pass


def _sha256(path):
    st = os.stat(path)
    key = (path, st.st_size, st.st_mtime)
    if key not in _VERIFIED:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 22), b""):
                h.update(b)
        _VERIFIED[key] = h.hexdigest()
    return _VERIFIED[key]


class Bundle:
    def __init__(self, bundle=None, repo=None, revision=None):
        self.local = bundle or os.environ.get("HAND_BUNDLE")
        self.repo = repo or os.environ.get("HAND_MODEL_REPO")
        self.revision = revision or os.environ.get("HAND_MODEL_REVISION")
        if not self.local and not self.repo:
            raise BundleError("no model bundle configured: set HAND_BUNDLE to a local bundle directory or HAND_MODEL_REPO "
                              "to a Hugging Face model repository")
        self.root = self.local
        if self.local:
            if not os.path.exists(os.path.join(self.local, "manifest.json")):
                raise BundleError(f"{self.local} is not a HAND bundle (manifest.json missing)")
        else:
            self.root = self._fetch(["manifest.json"])
        self.manifest = json.load(open(os.path.join(self.root, "manifest.json"), encoding="utf-8"))
        self.files = {f["path"]: f for f in self.manifest["files"]}

    def _fetch(self, patterns):
        try:
            from huggingface_hub import snapshot_download
        except ImportError as e:
            raise BundleError("huggingface_hub is required to download the models") from e
        try:
            return snapshot_download(self.repo, revision=self.revision, allow_patterns=patterns)
        except Exception as e:      # network, authentication, missing repository
            raise BundleError(f"could not download {patterns} from {self.repo}: {e}") from e

    @property
    def systems(self):
        return self.manifest["systems"]

    def prefetch(self, corpus, rescorer=False):
        """Download (once) the files a corpus needs; the rescorer's ByT5 model only when asked."""
        if self.local:
            return
        pats = [f"{corpus}/recognizer/*", f"{corpus}/localizer/*", f"{corpus}/charset.json", f"{corpus}/reading_order.pkl"]
        if rescorer:
            pats.append(f"{corpus}/rescorer/*")
        self.root = self._fetch(["manifest.json"] + pats)

    def path(self, rel):
        if rel not in self.files:
            raise BundleError(f"{rel} is not part of the bundle manifest")
        p = os.path.join(self.root, rel)
        if not os.path.exists(p):
            if self.local:
                raise BundleError(f"missing bundle file {p}")
            self.root = self._fetch([rel, "manifest.json"])
            p = os.path.join(self.root, rel)
        if _sha256(p) != self.files[rel]["sha256"]:
            raise BundleError(f"checksum mismatch for {rel}; the file is corrupt or not the released version")
        return p

    def json(self, rel):
        return json.load(open(self.path(rel), encoding="utf-8"))

    # ------------------------------------------------------------------ models

    def recognizer(self, corpus, name, device):
        from safetensors.torch import load_file
        from hand_paper_v1.models.hand import HANDModel
        meta = self.json(f"{corpus}/recognizer/{name}.json")
        charset = self.json(f"{corpus}/charset.json")
        m = HANDModel(meta["config"], len(charset))
        missing, unexpected = m.load_state_dict(load_file(self.path(f"{corpus}/recognizer/{name}.safetensors")), strict=True)
        m.to(device).eval()
        assert not getattr(m.decoder, "use_doc_pe", False)
        return m, meta["config"], charset

    def localizer(self, corpus, name, device):
        from safetensors.torch import load_file
        from hand_paper_v1.localizer.model import LineCoreNet
        meta = self.json(f"{corpus}/localizer/{name}.json")
        n = LineCoreNet(n_out=meta.get("n_out", 1))
        n.load_state_dict(load_file(self.path(f"{corpus}/localizer/{name}.safetensors")), strict=True)
        n.to(device).eval()
        return n, meta["geometry"]

    def reading_order(self, corpus):
        p = self.path(f"{corpus}/reading_order.pkl")        # checksum verified before unpickling
        with open(p, "rb") as f:
            return pickle.load(f)

    def byt5(self, corpus, device):
        from transformers import T5ForConditionalGeneration
        for f in ("config.json", "generation_config.json", "model.safetensors"):
            self.path(f"{corpus}/rescorer/byt5/{f}")
        m = T5ForConditionalGeneration.from_pretrained(os.path.join(self.root, corpus, "rescorer", "byt5"))
        return m.to(device).eval()


def default_device(prefer=None):
    """`prefer` ("cpu" / "cuda" / None = automatic). CUDA is used when it is available and not explicitly refused."""
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer == "cuda" and not torch.cuda.is_available():
        raise BundleError("CUDA was requested but no GPU is available")
    return torch.device("cuda" if torch.cuda.is_available() and prefer != "cpu" else "cpu")
