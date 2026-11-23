"""Package a trained model directory into a single-file sealed submission.

    python -m task_3.package <model_dir> <SID> [--name NAME]

``<model_dir>`` holds ``weights.pt`` (a torch state_dict) and ``config.json``,
whose ``"module"`` key names a self-contained model module such as
``task_3.model_t1``. That module imports only torch, numpy and the standard
library and defines ``load_model_dir(path, device)``. The packager

1. checks every import of the module against ``ALLOWED_IMPORTS``;
2. writes ``submissions/<SID>/submission.py``: a header, the module source
   verbatim and a generated ``Solver(CompetSolver)`` whose ``load_model``
   calls ``load_model_dir(meta["submission_dir"], meta["device"])``;
3. copies ``weights.pt`` and ``config.json`` next to it (minus the local host name);
4. zips the three files flat into ``submissions/<SID>.zip`` (fixed
   timestamps, so the archive is byte-reproducible) and prints their SHA-256.

The ZIP is what the human uploads. Nothing here touches the network.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

from task_3.data import ROOT

SUBMISSIONS = ROOT / "submissions"
# Root modules a submission may import. torch/numpy are in the worker image;
# the rest is standard library. scikit-learn, scipy, joblib and pickle are
# deliberately absent: v4-sealed may carry other versions, and no pickles.
ALLOWED_IMPORTS = {"__future__", "copy", "json", "math", "pathlib", "typing", "dataclasses",
                   "functools", "collections", "itertools", "warnings", "os", "time",
                   "numpy", "torch", "benchmark_utils"}
FILES = ("submission.py", "weights.pt", "config.json")
ZIP_DATE = (2026, 1, 1, 0, 0, 0)


def check_source(src: str) -> list[str]:
    """Problems that would break gate 1 (empty list = clean)."""
    problems = []
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots = [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                problems.append(f"line {node.lineno}: relative import")
                continue
            roots = [(node.module or "").split(".")[0]]
        else:
            roots = []
        for r in roots:
            if r not in ALLOWED_IMPORTS:
                problems.append(f"line {node.lineno}: import of '{r}' is not allowed")
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
            if name == "load":
                kw = {k.arg: k.value for k in node.keywords}
                base = getattr(fn, "value", None)
                if getattr(base, "id", "") == "torch":
                    v = kw.get("weights_only")
                    if not (isinstance(v, ast.Constant) and v.value is True):
                        problems.append(f"line {node.lineno}: torch.load without weights_only=True")
    return problems


def _git_sha() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short=12", "HEAD"], cwd=ROOT,
                                      text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "HEAD", "--", "src"], cwd=ROOT) != 0
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _inline_body(module: str, inlined: set[str]) -> str:
    """Source of ``module`` minus ``from __future__`` and imports of modules inlined before it."""
    src = Path(importlib.import_module(module).__file__).read_text()
    drop = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").split(".")[0] == "task_3":
            if node.module not in inlined:
                raise ValueError(f"{module} imports {node.module}, which is not inlined before it")
            drop.update(range(node.lineno, node.end_lineno + 1))
        elif isinstance(node, ast.Import) and any(a.name.split(".")[0] == "task_3" for a in node.names):
            raise ValueError(f"{module}: use 'from task_3.<module> import ...' so the packager can inline it")
    body = "\n".join(line for n, line in enumerate(src.splitlines(), 1)
                     if n not in drop and line.strip() != "from __future__ import annotations")
    problems = check_source(body)
    if problems:
        raise ValueError(f"{module} cannot be inlined:\n  " + "\n  ".join(problems))
    return body


# top-level names a later module may redefine on purpose (its loader replaces the earlier one)
REDEFINE_OK = {"load_model_dir"}


def top_level_names(src: str) -> set[str]:
    """Functions, classes and assigned names defined at the top level of ``src``."""
    names = set()
    for node in ast.parse(src).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            for t in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                names.update(e.id for e in ast.walk(t) if isinstance(e, ast.Name))
    return names


def build_source(module: str | list[str], name: str, provenance: str) -> str:
    """One self-contained submission.py: the model module(s) in dependency order, then the Solver.

    ``module`` is a module name or a list (dependencies first, e.g. ``["task_3.model_t1",
    "task_3.model_t2"]``); ``from task_3.<m> import ...`` lines between them are removed, so later
    modules use the names defined above them. The last module must define ``load_model_dir``.
    """
    modules = [module] if isinstance(module, str) else list(module)
    parts, inlined, defined = [], set(), {}
    for m in modules:
        body = _inline_body(m, inlined)
        # one namespace: a later module must not silently replace an earlier module's name
        clash = sorted(n for n in top_level_names(body) if n in defined and n not in REDEFINE_OK)
        if clash:
            raise ValueError(f"{m} redefines top-level names of {sorted({defined[n] for n in clash})}: {clash}")
        defined.update((n, m) for n in top_level_names(body) if n not in defined)
        parts.append(f"# {'-' * 74}\n# {m}\n# {'-' * 74}\n" + body.rstrip() + "\n")
        inlined.add(m)
    if "def load_model_dir(" not in parts[-1]:
        raise ValueError(f"{modules[-1]} must define load_model_dir(path, device)")
    header = (f'"""Track 3 sealed submission {name}: generated by task_3.package, do not edit.\n\n'
              f"Model code: {', '.join(modules)} ({provenance}), inlined verbatim\n"
              "below (imports between them removed), then the Solver. Weights: weights.pt\n"
              '(torch state_dict, weights_only=True) and config.json, read from meta["submission_dir"].\n"""\n\n'
              "from __future__ import annotations\n\n"
              "from benchmark_utils.base_solver import CompetSolver\n\n")
    solver = (f"\n\n# {'-' * 74}\n# Platform entry point (generated)\n# {'-' * 74}\n"
              "class Solver(CompetSolver):\n"
              f'    name = "{name}"\n\n'
              "    def load_model(self, meta):\n"
              '        return load_model_dir(meta["submission_dir"], meta.get("device", "cpu"))\n')
    out = header + "\n\n".join(parts).rstrip() + "\n" + solver
    problems = check_source(out)
    if problems:
        raise ValueError("generated submission.py fails the import check:\n  " + "\n  ".join(problems))
    compile(out, "submission.py", "exec")
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def package(model_dir: str | Path, sid: str, name: str | None = None,
            root: str | Path = SUBMISSIONS) -> Path:
    """Write ``<root>/<sid>/`` and ``<root>/<sid>.zip``; return the ZIP path."""
    model_dir, root = Path(model_dir), Path(root)
    cfg = json.loads((model_dir / "config.json").read_text())
    out_dir = root / sid
    out_dir.mkdir(parents=True, exist_ok=True)
    src = build_source(cfg["module"], name or sid, _git_sha())
    (out_dir / "submission.py").write_text(src)
    shutil.copyfile(model_dir / "weights.pt", out_dir / "weights.pt")
    # config.json travels with the upload: keep the audit provenance, drop the local host name
    cfg.get("provenance", {}).pop("host", None)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=1))
    zpath = root / f"{sid}.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for f in FILES:
            info = zipfile.ZipInfo(f, date_time=ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, (out_dir / f).read_bytes())
    return zpath


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir")
    ap.add_argument("sid")
    ap.add_argument("--name", default=None, help="Solver.name (default: SID)")
    args = ap.parse_args()
    zpath = package(args.model_dir, args.sid, args.name)
    out_dir = SUBMISSIONS / args.sid
    print(f"wrote {out_dir}/ and {zpath}")
    for f in FILES:
        print(f"  {f:<14} {(out_dir / f).stat().st_size:>10} B  sha256 {sha256(out_dir / f)}")
    print(f"  {zpath.name:<14} {zpath.stat().st_size:>10} B  sha256 {sha256(zpath)}")


if __name__ == "__main__":
    main()
