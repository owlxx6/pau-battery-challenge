"""Package a candidate as a self-contained submission folder: the folder to hand in, exactly three files.

    python -m src.forecast.package --candidate power_law --out submissions_final/power_law
        [--data data/raw/daher/train.parquet] [--kit data/raw/daher/kit] [--weights weights.json]

submission.py holds ALL the code (load_model / predict as in the organizers' kit): the helper modules it uses are inlined in it
(see bundle), nothing is imported from src/. weights.json is the single weights file, fitted on ALL the cells of --data (candidates
without weights, anchor_only, have two files). requirements.txt lists the inference dependencies as lower bounds of the versions
installed here (never ==). Every path is relative to the folder. Nothing is overwritten: an existing non-empty --out stops the command.
"""
import argparse
import ast
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from importlib import metadata
from pathlib import Path

import pandas as pd

from src.forecast import build, protocol
from src.forecast.schema import FEATURES

CANDIDATES = [*build.MODELS, "hybrid"]
INFERENCE_DEPENDENCIES = ["numpy"]  # the packaged code imports numpy and the standard library only
SUBMISSION_FILES = {"submission.py", "requirements.txt", "weights.json"}
LOCAL_DIRECTORIES = (build.CODE / "candidates", build.CODE)  # where the modules a candidate imports live
# Parts of a helper module that the submission never calls (fitting, diagnostics, command line, which also need pandas and src):
# left out of the single file. Everything that stays is copied unchanged.
NOT_FOR_INFERENCE = {
    "ood": {"fit", "evaluate", "main", "_weighted_quantile"},
    "ood_stress": {"fit", "fit_descriptors"},
}
# every candidate starts with "try: from common import ... / except ImportError: from src.forecast... import ..." (repo vs folder)
FALLBACK = re.compile(r"^try:\n((?:    .*\n)+?)except ImportError:[^\n]*\n(?:    .*\n)+", re.MULTILINE)

PRELUDE = '''import types


def _namespace(values):
    """The names a helper module defines, as attributes (the helper is inlined as a function, see src/forecast/package.py)."""
    return types.SimpleNamespace(**{key: value for key, value in values.items() if not key.startswith("__")})
'''

SMOKE = """
import importlib.util, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
folder, features = Path(sys.argv[1]), json.loads(sys.argv[2])
sys.path.insert(0, str(folder))  # what the organizers' worker does
spec = importlib.util.spec_from_file_location("submission", folder / "submission.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
model = module.load_model()
n = 40
history = pd.DataFrame({name: np.full(n, 0.5) for name in features})
history["EFC"] = np.arange(1.0, n + 1)
history["has_cu"] = True
history["EFC_last_cu"] = 1.0
history["soh_last_cu"] = 99.0
print(json.dumps(np.asarray(module.predict(model, history, np.array([60.0, 500.0, 5000.0])), dtype=float).tolist()))
"""


def vendor(source: str) -> str:
    """Keep the folder-local imports only: drop the `except ImportError` fallback to src.forecast and unindent the try body."""
    return FALLBACK.sub(lambda match: textwrap.dedent(match.group(1)), source)


def inference_requirements() -> str:
    return "".join(f"{name}>={metadata.version(name)}\n" for name in INFERENCE_DEPENDENCIES)


def imported_modules(source: str) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


# ---------------------------------------------------------------- single-file bundle
def module_file(name: str) -> Path | None:
    for directory in LOCAL_DIRECTORIES:
        if (directory / f"{name}.py").exists():
            return directory / f"{name}.py"
    return None


def line_span(node: ast.stmt) -> tuple[int, int]:
    first = min([node.lineno, *(decorator.lineno for decorator in getattr(node, "decorator_list", []))])
    return first, node.end_lineno


def splice(source: str, edits: dict[tuple[int, int], str]) -> str:
    """Replace whole line ranges (1-based, inclusive) of `source`; an empty text removes them."""
    lines = source.splitlines()
    for (first, last), text in sorted(edits.items(), reverse=True):
        lines[first - 1:last] = text.splitlines()
    return re.sub(r"\n{4,}", "\n\n\n", "\n".join(lines) + "\n")


def is_main_guard(node: ast.stmt) -> bool:
    return isinstance(node, ast.If) and isinstance(node.test, ast.Compare) and isinstance(node.test.left, ast.Name) and node.test.left.id == "__name__"


def bound_names(node: ast.stmt) -> list[str]:
    return [alias.asname or (alias.name.split(".")[0] if isinstance(node, ast.Import) else alias.name) for alias in node.names]


def prune_unused_imports(source: str) -> str:
    tree = ast.parse(source)
    used = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    edits = {line_span(node): "" for node in tree.body
             if isinstance(node, (ast.Import, ast.ImportFrom)) and not any(name in used for name in bound_names(node))}
    return splice(source, edits) if edits else source


def drop_for_inference(name: str, source: str) -> str:
    """Remove the training, diagnostic and command-line parts of a helper module, then the imports they leave unused."""
    drop = NOT_FOR_INFERENCE.get(name)
    if not drop:
        return source
    tree = ast.parse(source)
    edits = {line_span(node): "" for node in tree.body if (isinstance(node, ast.FunctionDef) and node.name in drop) or is_main_guard(node)}
    return prune_unused_imports(splice(source, edits))


def rewrite_local_imports(source: str) -> tuple[str, list[str]]:
    """Imports of our own modules become assignments from the namespace of that module, which the bundle defines earlier in the file."""
    edits: dict[tuple[int, int], str] = {}
    needed: list[str] = []
    for node in ast.parse(source).body:
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module and module_file(node.module):
            if any(alias.name == "*" for alias in node.names):
                raise ValueError(f"from {node.module} import * cannot be inlined")
            edits[line_span(node)] = f"{', '.join(bound_names(node))} = {', '.join(f'{node.module}.{alias.name}' for alias in node.names)}"
            needed.append(node.module)
        elif isinstance(node, ast.Import) and any(module_file(alias.name) for alias in node.names):
            if not all(module_file(alias.name) for alias in node.names):
                raise ValueError("an import mixing our own modules and others cannot be inlined")
            edits[line_span(node)] = "\n".join(f"{alias.asname} = {alias.name}" for alias in node.names if alias.asname)
            needed += [alias.name for alias in node.names]
    return (splice(source, edits) if edits else source), needed


def prepared(name: str) -> tuple[str, list[str]]:
    """Source of one of our modules as it goes into the bundle, and the modules of ours it needs."""
    source = drop_for_inference(name, vendor(module_file(name).read_text(encoding="utf-8")))
    return rewrite_local_imports(source)


def inlined_order(name: str) -> list[str]:
    """The modules of ours that `name` needs, directly or not, dependencies first."""
    order: list[str] = []

    def visit(module: str, path: tuple[str, ...]) -> None:
        if module in path:
            raise ValueError(f"circular import: {' -> '.join((*path, module))}")
        for dependency in prepared(module)[1]:
            if dependency not in order:
                visit(dependency, (*path, module))
                order.append(dependency)
    visit(name, ())
    return order


def check_reindentable(name: str, source: str) -> None:
    """Inlining indents the code: only docstrings may span several lines, any other multi-line string would change."""
    tree = ast.parse(source)
    docstrings = {id(node.body[0].value) for node in ast.walk(tree) if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef))
                  and node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and "\n" in node.value and id(node) not in docstrings:
            raise ValueError(f"{name}.py line {node.lineno}: a multi-line string that is not a docstring cannot be inlined")


def inline_module(name: str) -> str:
    body, _ = prepared(name)
    check_reindentable(name, body)
    return f"def _load_{name}():\n{textwrap.indent(body, '    ')}    return _namespace(locals())\n\n\n{name} = _load_{name}()\n"


def bundle(candidate: str) -> str:
    """The whole candidate as one source file: its own code unchanged, the modules it uses inlined before it as namespaces."""
    body, _ = prepared(candidate)
    modules = inlined_order(candidate)
    tree = ast.parse(body)
    has_docstring = bool(tree.body) and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant)
    lines = body.splitlines()
    head, rest = (lines[:tree.body[0].end_lineno], lines[tree.body[0].end_lineno:]) if has_docstring else ([], lines)
    inlined = "\n\n".join(inline_module(module) for module in modules)
    note = f"# Single file built by src.forecast.package: {', '.join(modules)} are inlined below, each as a namespace of the same name.\n" if modules else ""
    return "\n".join([*head, "", note + PRELUDE, "", inlined, "", *rest]).rstrip() + "\n" if modules else body


# ---------------------------------------------------------------- folder
def check_self_contained(folder: Path) -> None:
    """Every import of submission.py is the standard library or numpy; the folder holds the submission files and nothing else."""
    allowed = set(sys.stdlib_module_names) | set(INFERENCE_DEPENDENCIES)
    for file in sorted(folder.glob("*.py")):
        outside = imported_modules(file.read_text(encoding="utf-8")) - allowed
        if outside:
            raise ValueError(f"{file.name} imports {sorted(outside)}: not self-contained")
    files = {entry.name for entry in folder.iterdir()}
    if files - SUBMISSION_FILES or not {"submission.py", "requirements.txt"} <= files:
        raise ValueError(f"{folder} holds {sorted(files)}: expected submission.py, requirements.txt and weights.json only")


def ensure_empty(out: Path) -> None:
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} already exists and is not empty: remove it yourself to rebuild (nothing is overwritten)")


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")


def assemble_folder(candidate: str, out: Path, weights: dict | None, kit: Path | None = None) -> Path:
    ensure_empty(out)
    out.mkdir(parents=True, exist_ok=True)
    if candidate == "mean_rate":
        if kit is None:
            raise SystemExit("mean_rate is the organizers' own submission: pass --kit")
        shutil.copy(kit / "submissions" / "mean_rate" / "submission.py", out / "submission.py")
    else:
        write_text(out / "submission.py", bundle(candidate))
    if weights is not None:
        write_text(out / "weights.json", json.dumps(weights))
    write_text(out / "requirements.txt", inference_requirements())
    check_self_contained(out)
    return out


def smoke_test(folder: Path) -> list[float]:
    """Load and run the folder in a clean interpreter (-I: no PYTHONPATH, no cwd) started elsewhere, as the server's worker does."""
    with tempfile.TemporaryDirectory(prefix="package_smoke_") as elsewhere:
        result = subprocess.run([sys.executable, "-I", "-B", "-c", SMOKE, str(folder.resolve()), json.dumps(FEATURES)],
                                cwd=elsewhere, capture_output=True, text=True, encoding="utf-8", errors="replace")  # -B: no bytecode in the folder
    if result.returncode:
        raise RuntimeError(f"{folder} does not run on its own:\n{result.stderr[-2000:]}")
    values = json.loads(result.stdout.strip().splitlines()[-1])
    if not all(math.isfinite(v) and 0.0 <= v <= 100.0 for v in values):
        raise RuntimeError(f"{folder} predicts {values}: outside [0, 100] or not finite")
    return values


def fit_weights(candidate: str, data: Path, log=print) -> tuple[dict | None, int]:
    """Weights of one candidate fitted on every cell of the training file."""
    cells = protocol.cells_from_frame(pd.read_parquet(data))
    weights = build.train_split("final", cells, [candidate], log)
    return weights.get(candidate), len(cells)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidate", required=True, choices=CANDIDATES)
    parser.add_argument("--out", type=Path, required=True, help="folder to create (must not exist or be empty)")
    parser.add_argument("--data", type=Path, default=Path("data/raw/daher/train.parquet"), help="train.parquet, every cell of it is used")
    parser.add_argument("--kit", type=Path, default=Path("data/raw/daher/kit"), help="only for mean_rate (the organizers' own submission.py)")
    parser.add_argument("--weights", type=Path, help="reuse this weights.json instead of fitting (it must come from a fit on all cells)")
    args = parser.parse_args()

    ensure_empty(args.out)  # before the fit, which takes minutes
    if args.weights:
        weights, fitted_on = json.loads(args.weights.read_text(encoding="utf-8")), f"weights reused from {args.weights}"
    elif args.candidate == "anchor_only":
        weights, fitted_on = None, "nothing to fit"
    else:
        weights, cells = fit_weights(args.candidate, args.data)
        fitted_on = f"fitted on all {cells} cells of {args.data}"
    folder = assemble_folder(args.candidate, args.out, weights, args.kit)
    smoke_test(folder)
    print(f"{args.candidate}: {folder} ({fitted_on})")
    print("  files: " + ", ".join(sorted(file.name for file in folder.iterdir())))
    print("  requirements.txt: " + " ".join(folder.joinpath("requirements.txt").read_text(encoding="utf-8").split()))
    print("  runs on its own in a clean interpreter started elsewhere: ok")


if __name__ == "__main__":
    main()
