#!/usr/bin/env python3
"""Assemble the Hugging Face Space for the HAND demo from this repository.

The Space contains the Gradio app, its README with the Space metadata, and the import closure of the app inside this
repository (hand_paper_v1 / hand / hand_v2 modules, copied unchanged) plus the one data file those modules read at
import time. It contains no weights, no datasets and no example images: those come from the model repository named
by --model-repo (set as the Space variable HAND_MODEL_REPO).

    python demo/build_space.py --out /tmp/hand_space --model-repo <user>/<model-repo>
"""
import argparse
import ast
import os
import shutil

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKGS = ("hand_paper_v1", "hand", "hand_v2")
DATA = ["experiments/paragraph_recovery/frozen/PAGE_RECOVERY_V2.json",   # read by analysis/double_page at import
        "hand_paper_v1/deploy/registry.json", "LICENSE", "NOTICE.md", "licenses/LICENSE-CeCILL-C.md"]


def closure(entry):
    def modfile(mod):
        p = os.path.join(REPO, *mod.split("."))
        for c in (p + ".py", os.path.join(p, "__init__.py")):
            if os.path.exists(c):
                return os.path.relpath(c, REPO)
    seen, todo = set(), list(entry)
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        parts = f.split("/")
        for k in range(1, len(parts)):
            init = "/".join(parts[:k] + ["__init__.py"])
            if os.path.exists(os.path.join(REPO, init)) and init not in seen:
                todo.append(init)
        pkg = f[:-3].split("/")[:-1]
        for n in ast.walk(ast.parse(open(os.path.join(REPO, f)).read())):
            names = []
            if isinstance(n, ast.Import):
                names = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
                names = [n.module] + [n.module + "." + a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom):
                base = pkg[:len(pkg) - (n.level - 1)]
                mod = ".".join(base + (n.module.split(".") if n.module else []))
                names = [mod] + [mod + "." + a.name for a in n.names]
            for m in names:
                if m.split(".")[0] in PKGS:
                    ps = m.split(".")
                    for k in range(1, len(ps) + 1):
                        mf = modfile(".".join(ps[:k]))
                        if mf and mf not in seen:
                            todo.append(mf)
    return sorted(seen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-repo", default=None, help="Hugging Face model repository holding the bundle")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    if os.path.exists(out) and os.listdir(out):
        raise SystemExit(f"{out} is not empty")
    files = [f for f in closure(["demo/app.py"]) if f != "demo/app.py"]
    for rel in files + DATA:
        os.makedirs(os.path.dirname(os.path.join(out, rel)) or out, exist_ok=True)
        shutil.copy2(os.path.join(REPO, rel), os.path.join(out, rel))
    shutil.copy2(os.path.join(REPO, "demo", "app.py"), os.path.join(out, "app.py"))
    shutil.copy2(os.path.join(REPO, "demo", "requirements.txt"), os.path.join(out, "requirements.txt"))
    readme = open(os.path.join(REPO, "demo", "SPACE_README.md"), encoding="utf-8").read()
    readme = readme.replace("{{MODEL_REPO_LINE}}", f"models:\n  - {a.model_repo}\n" if a.model_repo else "")
    open(os.path.join(out, "README.md"), "w", encoding="utf-8").write(readme)
    print(len(files), "modules +", len(DATA), "data files ->", out)
    if a.model_repo:
        print(f"Set the Space variable HAND_MODEL_REPO={a.model_repo}")


if __name__ == "__main__":
    main()
