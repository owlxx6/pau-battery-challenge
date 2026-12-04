"""Score hybrid routing on the existing whole-cell validation splits.

    python -m src.forecast.hybrid_analysis --kit <kit> --valid <data/valid> \
        --submissions <results/forecast/submissions>
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import tempfile

from src.forecast import build, score
from src.forecast.common import load_json

SPLITS = {"v1": False, "v2": True}
OOD_SHARES = (0.15, 0.20)
ERROR_RATES = (0.10, 0.20, 0.30)

# Only the temporary scorer worker receives the true status of its split.
ROUTED_WORKER = """
from pathlib import Path
from common import load_json
from hybrid import Model, predict

class FixedDomain:
    def is_out_of_domain(self, history_df):
        return {out_of_domain}

def load_model():
    weights = load_json(Path(__file__).with_name("weights.json"))
    return Model(weights, FixedDomain())
"""


def official_run(kit: Path, valid: Path, weights: Path, split: str, candidate: str,
                 out_of_domain: bool = False) -> dict:
    with tempfile.TemporaryDirectory(prefix="hybrid_analysis_") as tmp:
        root = Path(tmp)
        folder = build.assemble(root, kit, [candidate])[candidate]
        shutil.copyfile(weights, folder / "weights.json")
        entry = folder / "submission.py"
        if candidate == "hybrid":
            entry.rename(folder / "hybrid.py")
            entry.write_text(ROUTED_WORKER.format(out_of_domain=out_of_domain), encoding="utf-8")
        return score.run_official(kit / "evaluate_future_soh.py", valid / split, entry, root / "report.json")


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
        for key in ("n_cells", "n_origins", "n_pairs"):
            if not (standalone[split][key] == reports[split, False][key] == reports[split, True][key]):
                raise RuntimeError(f"{split}: the models scored different forecast pairs")

    mae = {key: report["mae_macro_cell_pts"] for key, report in reports.items()}
    oracle = [mae[split, true_route] for split, true_route in SPLITS.items()]
    switched = [mae[split, not true_route] for split, true_route in SPLITS.items()]
    print("MAE (SoH points). Hidden mixtures weight each cell equally.")
    print(f"{'Strategy':<26}{'v1':>11}{'v2':>11}{'15% OOD':>11}{'20% OOD':>11}")
    show("power_law standalone", *(standalone[split]["mae_macro_cell_pts"] for split in SPLITS))
    show("Hybrid power_law route", mae["v1", True], mae["v2", True])
    show("residual_ml", mae["v1", False], mae["v2", False])
    show("Oracle hybrid", *oracle)
    for rate in ERROR_RATES:
        # A flip selects the opposite model for all origins of a cell. Macro-cell
        # MAE is linear in those choices, so this is the exact expectation over
        # uniform random flips instead of a seed-dependent sample average.
        show(f"{rate:.0%} routing errors", *(mix(good, bad, rate) for good, bad in zip(oracle, switched)))


if __name__ == "__main__":
    main()
