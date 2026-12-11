"""Use definitions of the frozen (hash-pinned) evaluation modules without importing those modules.

Some frozen modules import, at module level, code the deployed pipeline never runs (evaluation diagnostics, the mT5
study) and with it the GPL-licensed Levenshtein package. `load` compiles only the named top-level definitions from the
frozen file's own source, so the deployed code runs exactly the evaluated code while its dependency set stays
permissively licensed.
"""
import ast
import importlib.util
import math
import os
from collections import Counter, defaultdict

import numpy as np

_CACHE = {}


def load(module, names, env=None):
    """{name: object} for top-level functions / classes / assignments `names` of `module` (dotted name)."""
    key = (module, tuple(names))
    if key not in _CACHE:
        path = importlib.util.find_spec(module).origin
        tree = ast.parse(open(path, encoding="utf-8").read(), path)
        keep = []
        for n in tree.body:
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names:
                keep.append(n)
            elif isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in n.targets):
                keep.append(n)
        found = {n.name for n in keep if hasattr(n, "name")} | {t.id for n in keep if isinstance(n, ast.Assign)
                                                                 for t in n.targets if isinstance(t, ast.Name)}
        missing = set(names) - found
        if missing:
            raise ImportError(f"{module}: {sorted(missing)} not found")
        ns = {"math": math, "np": np, "Counter": Counter, "defaultdict": defaultdict, "os": os, **(env or {})}
        exec(compile(ast.Module(body=keep, type_ignores=[]), path, "exec"), ns)
        _CACHE[key] = {k: ns[k] for k in names}
    return _CACHE[key]
