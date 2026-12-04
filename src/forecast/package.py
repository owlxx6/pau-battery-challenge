"""Package a candidate as a self-contained submission folder: the folder to hand in.

    python -m src.forecast.package --candidate power_law --out submissions_final/power_law
        [--data data/raw/daher/train.parquet] [--kit data/raw/daher/kit] [--weights weights.json]

The folder holds submission.py (load_model / predict as in the organizers' kit), the helper modules it needs copied next to it
(imports rewritten so that nothing comes from src/), weights.json fitted on ALL the cells of --data, and requirements.txt with the
inference dependencies as lower bounds taken from the versions installed here (never ==). Every path is relative to the folder.
Nothing is overwritten: an existing non-empty --out stops the command.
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

CANDIDATES = build.MODELS
INFERENCE_DEPENDENCIES = ["numpy"]  # the packaged code imports numpy and the standard library only
# every candidate starts with "try: from common import ... / except ImportError: from src.forecast... import ..." (repo vs folder)
FALLBACK = re.compile(r"^try:\n((?:    .*\n)+?)except ImportError:[^\n]*\n(?:    .*\n)+", re.MULTILINE)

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


def check_self_contained(folder: Path) -> None:
    """Every import of every .py in the folder is the standard library, numpy or a module of the folder itself (so never src)."""
    own = {file.stem for file in folder.glob("*.py")}
    allowed = set(sys.stdlib_module_names) | set(INFERENCE_DEPENDENCIES) | own
    for file in sorted(folder.glob("*.py")):
        outside = imported_modules(file.read_text(encoding="utf-8")) - allowed
        if outside:
            raise ValueError(f"{file.name} imports {sorted(outside)}: not self-contained")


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
        sources = {"submission.py": build.CODE / "candidates" / f"{candidate}.py", "common.py": build.CODE / "common.py",
                   **{helper: build.CODE / "candidates" / helper for helper in build.HELPERS.get(candidate, [])}}
        for name, source in sources.items():
            write_text(out / name, vendor(source.read_text(encoding="utf-8")))
    if weights is not None:
        write_text(out / "weights.json", json.dumps(weights))
    write_text(out / "requirements.txt", inference_requirements())
    check_self_contained(out)
    return out


def smoke_test(folder: Path) -> list[float]:
    """Load and run the folder in a clean interpreter (-I: no PYTHONPATH, no cwd) started elsewhere, as the server's worker does."""
    with tempfile.TemporaryDirectory(prefix="package_smoke_") as elsewhere:
        result = subprocess.run([sys.executable, "-I", "-B", "-c", SMOKE, str(folder.resolve()), json.dumps(FEATURES)],
                                cwd=elsewhere, capture_output=True, text=True, encoding="utf-8", errors="replace")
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
