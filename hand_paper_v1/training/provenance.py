"""Run provenance (Phase 39): no anonymous checkpoints."""
import hashlib
import os
import platform
import subprocess
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def run_provenance(config_path, manifest_path, seed, extra=None):
    status = _git("status", "--porcelain", "--", "hand_paper_v1", os.path.relpath(config_path, ROOT))
    return {
        "label": "ARXIV_V1_RECONSTRUCTION",
        "git_commit": _git("rev-parse", "HEAD"),
        "dirty_tree_hand_paper_v1_or_configs": bool(status),
        "dirty_files": status.splitlines() if status else [],
        "config": os.path.relpath(config_path, ROOT), "config_sha256": sha256_file(config_path),
        "manifest": os.path.relpath(manifest_path, ROOT), "manifest_sha256": sha256_file(manifest_path),
        "seed": seed,
        "command": " ".join(sys.argv),
        "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        **(extra or {}),
    }
