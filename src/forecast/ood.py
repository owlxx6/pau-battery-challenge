"""Causal OOD detector for Daher histories. NumPy only at inference.

Training and local validation (pandas/pyarrow needed only here):
  python -m src.forecast.ood --data path/to/train.parquet --out results/ood

Use from a hybrid submission: detector = OODDetector(weights['ood']);
result = detector.classify(history_df). Only public history columns are read.
"""
import argparse
import json
from pathlib import Path

import numpy as np

CUMULATIVE = (
    'hot_hours_cumulative', 'cold_hours_cumulative',
    'high_soc_hours_cumulative', 'high_c_rate_hours_cumulative',
)
FEATURE_NAMES = (
    't_mean', 'soc_mean', 'hot_hours_per_efc', 'cold_hours_per_efc',
    'high_soc_hours_per_efc', 'high_c_rate_hours_per_efc',
)
INPUT_COLUMNS = ('EFC', 'duration_hours', 't_mean', 'soc_mean', *CUMULATIVE)
# Scale floors keep constant/near-constant training features numerically stable.
# Last four dimensions are log1p(hours/EFC), not raw hours/EFC.
SCALE_FLOOR = np.array([1.0, 0.02, 0.1, 0.1, 0.1, 0.1])
LANDMARKS = (1, 9, 17, 33, 65, 129, 257, 513, 1025, 2049, 4097, 8193, 16385)


def prefix_descriptors(history, positions=None):
    """Raw physical features at specified zero-based prefix endpoints.

    Weighted means use positive duration_hours only. Cumulative stress uses
    the value visible at the endpoint divided by cumulative EFC (minimum 1
    EFC to stabilize very early histories). Invalid rows are not imputed from
    future observations. A descriptor with missing values is insufficient.
    Caller must supply the history in chronological order, as in the kit.
    """
    n = len(history)
    idx = np.arange(n) if positions is None else np.asarray(positions, dtype=int)
    if np.any((idx < 0) | (idx >= n)):
        raise ValueError('prefix endpoint outside history')
    if n == 0:
        return np.empty((0, len(FEATURE_NAMES)), float)
    duration = np.asarray(history['duration_hours'], float)
    columns = []
    for name in ('t_mean', 'soc_mean'):
        values = np.asarray(history[name], float)
        good = np.isfinite(values) & np.isfinite(duration) & (duration > 0)
        w = np.where(good, duration, 0.0)
        numerator = np.cumsum(np.where(good, values, 0.0) * w)[idx]
        denominator = np.cumsum(w)[idx]
        columns.append(np.divide(numerator, denominator,
                                 out=np.full(len(idx), np.nan), where=denominator > 0))
    efc = np.asarray(history['EFC'], float)[idx]
    valid_efc = np.isfinite(efc) & (efc >= 0)
    for name in CUMULATIVE:
        hours = np.asarray(history[name], float)[idx]
        columns.append(np.where(valid_efc & np.isfinite(hours) & (hours >= 0),
                                hours / np.maximum(efc, 1.0), np.nan))
    return np.column_stack(columns)


def describe(history):
    """One raw descriptor from the currently available history, no target."""
    if len(history) == 0:
        return np.full(len(FEATURE_NAMES), np.nan)
    return prefix_descriptors(history, [len(history) - 1])[0]


def _transform(raw):
    out = np.asarray(raw, float).copy()
    out[..., 2:] = np.log1p(out[..., 2:])
    return out


def _distances(query, refs, groups, k, excluded=None):
    """Mean distance to k DISTINCT cells (closest prefix per cell)."""
    starts = np.r_[0, np.flatnonzero(np.diff(groups)) + 1]
    n_cells = len(starts)
    effective_k = min(k, n_cells - int(excluded is not None))
    if effective_k < 1:
        raise ValueError('at least two training cells are needed for calibration')
    output = []
    for start in range(0, len(query), 64):
        q = query[start:start + 64]
        d = np.sqrt(np.mean((q[:, None, :] - refs[None, :, :]) ** 2, axis=2))
        cell_d = np.minimum.reduceat(d, starts, axis=1)
        if excluded is not None:
            ex = excluded[start:start + len(q)]
            cell_d[np.arange(len(q)), ex] = np.inf
        nearest = np.partition(cell_d, effective_k - 1, axis=1)[:, :effective_k]
        output.extend(nearest.mean(axis=1))
    return np.asarray(output, float)


def _weighted_quantile(values, groups, q):
    # Every training cell has equal total weight, even if it lives longer.
    counts = np.bincount(groups)
    weights = 1.0 / counts[groups]
    order = np.argsort(values, kind='stable')
    cumulative = np.cumsum(weights[order])
    pos = min(np.searchsorted(cumulative, q * cumulative[-1]), len(order) - 1)
    return float(values[order[pos]])


def fit(train_cells, quantile=0.95, k=3):
    """Return JSON-ready weights fitted on TRAINING cells only.

    train_cells: {cell_id: chronological DataFrame}, as returned by protocol.
    Reference pool contains several observed prefixes per cell. The threshold
    uses leave-one-cell-out neighbor distances (shared train-only scaling).
    """
    if not 0 < quantile < 1 or k < 1:
        raise ValueError('quantile must be between 0 and 1 and k positive')
    raw, groups = [], []
    n_cells = 0
    for _, history in sorted(train_cells.items()):
        if not len(history):
            continue
        positions = sorted({n - 1 for n in LANDMARKS if n <= len(history)} | {len(history) - 1})
        x = prefix_descriptors(history, positions)
        x = x[np.isfinite(x).all(axis=1)]
        if not len(x):
            continue
        raw.extend(x)
        groups.extend([n_cells] * len(x))
        n_cells += 1
    if n_cells < 2:
        raise ValueError('need at least two training cells with valid stress descriptors')
    groups = np.asarray(groups, int)
    x = _transform(np.asarray(raw))
    center = np.median(x, axis=0)
    scale = np.maximum(np.percentile(x, 75, axis=0) - np.percentile(x, 25, axis=0), SCALE_FLOOR)
    z = (x - center) / scale
    # Same neighbor count for inference and leave-one-cell-out calibration.
    k = min(int(k), n_cells - 1)
    loo = _distances(z, z, groups, k, excluded=groups)
    threshold = max(_weighted_quantile(loo, groups, quantile), 1e-8)
    return {'version': 1, 'feature_names': list(FEATURE_NAMES), 'center': center.tolist(),
            'scale': scale.tolist(), 'reference_z': z.tolist(), 'groups': groups.tolist(),
            'threshold': threshold, 'k': k, 'quantile': float(quantile), 'n_train_cells': n_cells}


class OODDetector:
    """Stateless inference: safe to call on different cells or shorter prefixes."""
    def __init__(self, weights):
        if tuple(weights['feature_names']) != FEATURE_NAMES:
            raise ValueError('incompatible OOD feature names')
        self.center = np.asarray(weights['center'], float)
        self.scale = np.asarray(weights['scale'], float)
        self.refs = np.asarray(weights['reference_z'], float)
        self.groups = np.asarray(weights['groups'], int)
        self.threshold = float(weights['threshold'])
        self.k = int(weights['k'])

    def distances(self, raw):
        raw = np.atleast_2d(np.asarray(raw, float))
        good = np.isfinite(raw).all(axis=1) & (raw[:, 2:] >= 0).all(axis=1)
        result = np.full(len(raw), np.inf)
        if good.any():
            z = (_transform(raw[good]) - self.center) / self.scale
            result[good] = _distances(z, self.refs, self.groups, self.k)
        return result

    def classify(self, history_df):
        raw = describe(history_df)
        d = float(self.distances(raw)[0])
        sufficient = bool(np.isfinite(d))
        return {'distance': d if sufficient else None, 'threshold': self.threshold,
                'is_ood': bool(d > self.threshold), 'sufficient_history': sufficient,
                'features': {name: float(v) if np.isfinite(v) else None
                             for name, v in zip(FEATURE_NAMES, raw)}}


def evaluate(detector, cells, stride=8):
    """Diagnostics per held-out cell on the kit's forecast origins only."""
    rows = []
    for name, frame in cells.items():
        efc = frame['EFC'].to_numpy(float)
        positions = [i for i in range(0, len(frame), stride)
                     if np.any(efc[i + stride::stride] > efc[i])]
        if not positions:
            continue
        raw = prefix_descriptors(frame, positions)
        d = detector.distances(raw)
        valid = np.isfinite(d)
        rows.append({'cell_id': name, 'domain_id': frame['domain_id'].iloc[0],
                     'origins': len(d), 'insufficient_rate': float((~valid).mean()),
                     'ood_rate': float((d[valid] > detector.threshold).mean()) if valid.any() else np.nan,
                     'control_rate': float((d > detector.threshold).mean()),
                     'median_distance': float(np.median(d[valid])) if valid.any() else np.nan})
    return rows


def main():
    import pandas as pd
    from src.forecast.protocol import cells_from_frame
    from src.forecast.validation import split_cells

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('results/ood'))
    parser.add_argument('--quantile', type=float, default=0.95)
    parser.add_argument('--neighbors', type=int, default=3)
    args = parser.parse_args()
    frame = pd.read_parquet(args.data)
    splits = split_cells(frame)
    cells = cells_from_frame(frame)
    args.out.mkdir(parents=True, exist_ok=True)
    summary = []
    for name, split in splits.items():
        train = {c: cells[c] for c in split['train']}
        weights = fit(train, args.quantile, args.neighbors)
        (args.out / f'ood_weights_{name}.json').write_text(json.dumps(weights, allow_nan=False), encoding='utf-8')
        print(f"\n{name}: train={len(train)}, threshold={weights['threshold']:.4f}", flush=True)
        if not split['valid']:
            continue
        assert not set(split['train']) & set(split['valid'])
        report = pd.DataFrame(evaluate(OODDetector(weights), {c: cells[c] for c in split['valid']}))
        if report.empty:
            print('No valid forecast origins')
            continue
        report.to_csv(args.out / f'ood_cells_{name}.csv', index=False)
        for domain, group in [('ALL', report), *list(report.groupby('domain_id'))]:
            row = {'split': name, 'domain_id': domain, 'cells': len(group), 'threshold': weights['threshold'],
                   **{col: float(group[col].mean()) for col in ('ood_rate', 'control_rate', 'insufficient_rate', 'median_distance')}}
            summary.append(row)
            print(f"  {domain}: cells={len(group)}, OOD={row['ood_rate']:.1%}, "
                  f"control={row['control_rate']:.1%}, insufficient={row['insufficient_rate']:.1%}, "
                  f"mean cell-median distance={row['median_distance']:.3f}", flush=True)
    pd.DataFrame(summary).to_csv(args.out / 'ood_summary.csv', index=False)
    print(f'\nReports and JSON weights: {args.out}')


if __name__ == '__main__':
    main()
