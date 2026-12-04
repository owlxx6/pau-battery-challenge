"""Package a candidate as a self-contained submission folder: the folder to hand in.

    python -m src.forecast.package --candidate power_law --out submissions_final/power_law
        [--data data/raw/daher/train.parquet] [--kit data/raw/daher/kit] [--weights weights.json]

Each folder contains submission.py with its inference helpers inlined, requirements.txt, and one weights file.
Hybrid uses weights.pkl. The other candidates use weights.json. Weights are fitted on all cells of --data by default.
Nothing is overwritten: an existing non-empty --out stops the command.
"""
import argparse
import ast
import json
import math
import pickle
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path

import pandas as pd

from src.forecast import build, protocol
from src.forecast.candidates.hybrid import MIN_DETECTOR_ROWS
from src.forecast.schema import FEATURES

CANDIDATES = [*build.MODELS, "hybrid"]
OOD_INFERENCE = {"CUMULATIVE", "FEATURE_NAMES", "prefix_descriptors", "describe", "_transform", "_distances", "OODDetector"}
HELPER_NAMES = {
    "power_law": {"Model": "PowerLawModel", "predict": "predict_power_law"},
    "residual_ml": {"Model": "ResidualModel", "predict": "predict_residual", "FEATURE_NAMES": "RESIDUAL_FEATURE_NAMES"},
}
PICKLE_LOADER = '''
def load_model() -> Model:
    with (Path(__file__).resolve().parent / "weights.pkl").open("rb") as stream:
        return model_from_weights(pickle.load(stream))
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


class InlineNames(ast.NodeTransformer):
    def __init__(self, names: dict[str, str]) -> None:
        self.names = names

    def visit_Name(self, node: ast.Name) -> ast.Name:
        node.id = self.names.get(node.id, node.id)
        return node

    def visit_Attribute(self, node: ast.Attribute):
        if isinstance(node.value, ast.Name) and node.value.id in HELPER_NAMES:
            name = HELPER_NAMES[node.value.id].get(node.attr, node.attr)
            return ast.copy_location(ast.Name(id=name, ctx=node.ctx), node)
        return self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        node.name = self.names.get(node.name, node.name)
        return self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.ClassDef:
        node.name = self.names.get(node.name, node.name)
        return self.generic_visit(node)


def inline_source(candidate: str) -> str:
    """Flatten only the repository inference modules, keeping the public worker entry points."""
    code = build.CODE
    helpers = [code / "candidates" / name for name in build.HELPERS.get(candidate, [])]
    sources = [code / "common.py", *helpers]
    if candidate == "hybrid":
        sources.append(code / "ood.py")
    sources.append(code / "candidates" / f"{candidate}.py")
    imports: dict[str, None] = {}
    bodies = []
    for path in sources:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = HELPER_NAMES.get(path.stem, {}) if path in helpers else {}
        body = []
        for node in tree.body:
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                continue  # module docstring
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                if path.stem != "ood" or ast.unparse(node) == "import numpy as np":
                    imports[ast.unparse(node)] = None
                continue
            if isinstance(node, ast.Try) and all(isinstance(item, (ast.Import, ast.ImportFrom)) for item in node.body):
                continue  # dual repo/local imports are provided by the inlined code
            if isinstance(node, ast.FunctionDef) and node.name == "load_model" and (path in helpers or candidate == "hybrid"):
                continue
            if path.stem == "ood":
                name = node.targets[0].id if isinstance(node, ast.Assign) else getattr(node, "name", None)
                if name not in OOD_INFERENCE:
                    continue
            body.append(InlineNames(names).visit(node))
        bodies.append(f"# {path.name}\n" + ast.unparse(ast.Module(body=body, type_ignores=[])))
    if candidate == "hybrid":
        imports["import pickle"] = None
        bodies.append(PICKLE_LOADER.strip())
    return "\n\n".join(["\n".join(imports), *bodies]) + "\n"


def inference_requirements(candidate: str = "power_law") -> str:
    requirements = "numpy>=1.26\n"
    if candidate == "hybrid":
        major, minor = map(int, metadata.version("scikit-learn").split(".")[:2])
        requirements += f"scikit-learn>={major}.{minor},<{major}.{minor + 1}\n"
    return requirements


def imported_modules(source: str) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


def check_self_contained(folder: Path) -> None:
    source = folder / "submission.py"
    outside = imported_modules(source.read_text(encoding="utf-8")) - (sys.stdlib_module_names | {"numpy"})
    if outside:
        raise ValueError(f"{source.name} imports {sorted(outside)}: not self-contained")


def check_layout(folder: Path) -> Path:
    entries = {item.name: item for item in folder.iterdir()}
    weights = {"weights.json", "weights.pkl"} & entries.keys()
    if (len(weights) != 1 or entries.keys() != {"submission.py", "requirements.txt"} | weights
            or any(not item.is_file() or item.is_symlink() for item in entries.values())):
        raise ValueError(f"{folder}: expected exactly submission.py, requirements.txt and one weights file, found {sorted(entries)}")
    check_self_contained(folder)
    return entries[next(iter(weights))]


def write_weights(path: Path, weights: dict) -> None:
    if path.suffix == ".pkl":
        payload = {**weights, "min_detector_rows": MIN_DETECTOR_ROWS}
        path.write_bytes(pickle.dumps(payload, protocol=4))
    else:
        write_text(path, json.dumps(weights, allow_nan=False))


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
        source = (kit / "submissions" / "mean_rate" / "submission.py").read_text(encoding="utf-8")
    else:
        source = inline_source(candidate)
    write_text(out / "submission.py", source)
    write_weights(out / ("weights.pkl" if candidate == "hybrid" else "weights.json"), weights if weights is not None else {})
    write_text(out / "requirements.txt", inference_requirements(candidate))
    check_layout(out)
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
