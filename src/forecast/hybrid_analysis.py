"""Score hybrid routing on the existing whole-cell validation splits.

    python -m src.forecast.hybrid_analysis --kit <kit> --valid <data/valid> \
        --submissions <results/forecast/submissions>
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import shutil
import tempfile

import pandas as pd

from src.forecast import build, protocol, score
from src.forecast.candidates import hybrid
from src.forecast.common import load_json

SPLITS = {"v1": False, "v2": True}
OOD_SHARES = (0.15, 0.20)
ERROR_RATES = (0.10, 0.20, 0.30)
TARGETED_CELLS = 4
REPORT_COUNTS = ("n_cells", "n_origins", "n_pairs")

# Only the temporary scorer worker receives the analysis routes in scorer order.
ROUTED_WORKER = """
from itertools import repeat
from pathlib import Path
from common import load_json
from hybrid import Model, predict

routes = {route_iterator}

class FixedDomain:
    def __init__(self, out_of_domain):
        self.out_of_domain = out_of_domain

    def is_out_of_domain(self, history_df):
        return self.out_of_domain

class AnalysisModel:
    def __init__(self, weights):
        self.weights = weights

    def __deepcopy__(self, memo):
        # Daher deep-copies once per cell, before its first forecast.
        return Model(self.weights, FixedDomain(next(routes)))

def load_model():
    return AnalysisModel(load_json(Path(__file__).with_name("weights.json")))
"""


def official_run(kit: Path, valid: Path, weights: Path, split: str, candidate: str,
                 out_of_domain: bool = False, *, cell_routes: list[bool] | None = None) -> dict:
    with tempfile.TemporaryDirectory(prefix="hybrid_analysis_") as tmp:
        root = Path(tmp)
        folder = build.assemble(root, kit, [candidate])[candidate]
        shutil.copyfile(weights, folder / "weights.json")
        entry = folder / "submission.py"
        if candidate == "hybrid":
            entry.rename(folder / "hybrid.py")
            routes = f"repeat({out_of_domain!r})" if cell_routes is None else f"iter({cell_routes!r})"
            entry.write_text(ROUTED_WORKER.format(route_iterator=routes), encoding="utf-8")
        return score.run_official(kit / "evaluate_future_soh.py", valid / split, entry, root / "report.json")


class FixedDomain:
    def __init__(self, out_of_domain: bool) -> None:
        self.out_of_domain = out_of_domain

    def is_out_of_domain(self, history_df) -> bool:
        return self.out_of_domain


def targeted_run(kit: Path, valid: Path, weights_path: Path, split: str, reports: dict) -> tuple[float, pd.Series, float]:
    """Find the worst four flips relative to the delayed oracle and score them with Daher."""
    frame = pd.read_parquet(valid / split / "test.parquet")
    cells = protocol.cells_from_frame(frame)
    weights = load_json(weights_path)
    mae_by_route = {}
    for route in (False, True):
        def make_predictor(_cell_id: str):
            return partial(hybrid.predict, hybrid.Model(weights, FixedDomain(route)))

        per_cell = protocol.replay(make_predictor, cells).set_index("cell_id")
        official = reports[split, route]
        counts = (len(per_cell), per_cell["origins"].sum(), per_cell["pairs"].sum())
        if (counts != tuple(official[key] for key in REPORT_COUNTS)
                or abs(per_cell["mae"].mean() - official["mae_macro_cell_pts"]) > score.TOLERANCE):
            raise RuntimeError(f"{split}: per-cell replay differs from the official score for route {route}")
        mae_by_route[route] = per_cell["mae"]

    correct = SPLITS[split]
    loss = mae_by_route[not correct] - mae_by_route[correct]
    worst = loss.nlargest(TARGETED_CELLS)
    # Match the scorer's groupby(sort=False), including cells with zero forecast pairs.
    cell_routes = [not correct if name in worst.index else correct for name in frame["cell_id"].drop_duplicates()]
    targeted = official_run(kit, valid, weights_path, split, "hybrid", cell_routes=cell_routes)
    oracle = reports[split, correct]
    expected = oracle["mae_macro_cell_pts"] + worst.sum() / oracle["n_cells"]
    if (any(targeted[key] != oracle[key] for key in REPORT_COUNTS)
            or abs(targeted["mae_macro_cell_pts"] - expected) > score.TOLERANCE):
        raise RuntimeError(f"{split}: official score differs from the four selected per-cell flips")
    positive_loss = loss.clip(lower=0.0).sum()
    share = float(worst.clip(lower=0.0).sum() / positive_loss) if positive_loss else 0.0
    return targeted["mae_macro_cell_pts"], worst, share


def mix(in_domain: float, out_of_domain: float, out_of_domain_share: float) -> float:
    return (1.0 - out_of_domain_share) * in_domain + out_of_domain_share * out_of_domain


def show(label: str, v1: float, v2: float) -> None:
    scores = (v1, v2, *(mix(v1, v2, share) for share in OOD_SHARES))
    print(f"{label:<26}" + "".join(f"{value:>11.6f}" for value in scores))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "valid", "submissions"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    weights = {}
    for split in SPLITS:
        residual_path = args.submissions / "residual_ml" / f"weights_{split}.json"
        power_path = args.submissions / "power_law" / f"weights_{split}.json"
        if load_json(residual_path)["power_law"] != load_json(power_path):
            raise ValueError(f"{split}: hybrid's embedded power_law differs from standalone weights")
        weights[split] = {"hybrid": residual_path, "power_law": power_path}

    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {(split, route): pool.submit(official_run, args.kit, args.valid, weights[split]["hybrid"],
                                           split, "hybrid", route)
                for split in SPLITS for route in (False, True)}
        standalone_jobs = {split: pool.submit(official_run, args.kit, args.valid, weights[split]["power_law"],
                                             split, "power_law") for split in SPLITS}
        reports = {key: job.result() for key, job in jobs.items()}
        standalone = {split: job.result() for split, job in standalone_jobs.items()}

    for split in SPLITS:
        for key in REPORT_COUNTS:
            if not (standalone[split][key] == reports[split, False][key] == reports[split, True][key]):
                raise RuntimeError(f"{split}: the models scored different forecast pairs")

    mae = {key: report["mae_macro_cell_pts"] for key, report in reports.items()}
    oracle = [mae[split, true_route] for split, true_route in SPLITS.items()]
    switched = [mae[split, not true_route] for split, true_route in SPLITS.items()]
    print("MAE (SoH points). Hidden mixtures weight each cell equally.")
    print(f"{'Strategy':<26}{'v1':>11}{'v2':>11}{'15% OOD':>11}{'20% OOD':>11}")
    show("power_law standalone", *(standalone[split]["mae_macro_cell_pts"] for split in SPLITS))
    show("Delayed power_law route", mae["v1", True], mae["v2", True])
    show("residual_ml", mae["v1", False], mae["v2", False])
    show("Oracle hybrid", *oracle)
    for rate in ERROR_RATES:
        # A flip selects the opposite route once the detector is called. Macro-cell
        # MAE is linear in those choices, so this is the exact expectation over
        # uniform random flips instead of a seed-dependent sample average.
        show(f"{rate:.0%} routing errors", *(mix(good, bad, rate) for good, bad in zip(oracle, switched)))

    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {split: pool.submit(targeted_run, args.kit, args.valid, weights[split]["hybrid"], split, reports)
                for split in SPLITS}
        for index, (split, job) in enumerate(jobs.items()):
            targeted, worst, share = job.result()
            scores = oracle.copy()
            scores[index] = targeted
            show(f"4 worst flips on {split}", *scores)
            print(f"  {len(worst)}/{reports[split, SPLITS[split]]['n_cells']} cells, {share:.1%} of positive loss on {split}")
            print("  MAE delta by cell: " + ", ".join(f"{cell}: {delta:+.4f}" for cell, delta in worst.items()))


if __name__ == "__main__":
    main()
