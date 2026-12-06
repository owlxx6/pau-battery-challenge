"""Energy measurement behind ONE swappable function: make_tracker(tracker_config).

A tracker exposes start(), stop() and measure(stage), a context manager yielding a dict
that holds kWh, gCO2 and wall_s once the block exits.
To plug in an organizer-provided tool: set {"tracker": {"kind": "package.module:ClassName", ...}}
in the config (the class implements the same three methods), or edit make_tracker below.
"""
import importlib
import logging
import time
from collections.abc import Callable
from contextlib import contextmanager

import numpy as np


class NullTracker:
    """Wall time only."""
    name = "none"

    def __init__(self, **_):
        pass

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    @contextmanager
    def measure(self, stage: str):
        result = {"kWh": np.nan, "gCO2": np.nan, "wall_s": np.nan}
        start = time.perf_counter()
        try:
            yield result
        finally:
            result["wall_s"] = time.perf_counter() - start


class CodeCarbonTracker:
    """codecarbon offline tracker: no network call, carbon intensity from the country mix.
    tracking_mode="process" attributes to this process its share of CPU/RAM power.
    On Windows without RAPL access, CPU power is estimated from TDP x utilisation."""
    name = "codecarbon"

    def __init__(self, country_iso_code: str = "FRA", tracking_mode: str = "process", measure_power_secs: float = 1):
        from codecarbon import OfflineEmissionsTracker
        logging.getLogger("codecarbon").setLevel(logging.ERROR)  # run.py runs 2 instances on purpose
        self.tracker = OfflineEmissionsTracker(
            country_iso_code=country_iso_code, tracking_mode=tracking_mode,
            measure_power_secs=measure_power_secs, output_methods=[], log_level="error",
        )  # output_methods=[]: we log ourselves, no emissions.csv side file

    def start(self) -> None:
        self.tracker.start()

    def stop(self) -> None:
        self.tracker.stop()

    @contextmanager
    def measure(self, stage: str):
        result = {"kWh": np.nan, "gCO2": np.nan, "wall_s": np.nan}
        self.tracker.start_task(stage)
        start = time.perf_counter()
        try:
            yield result
        finally:
            result["wall_s"] = time.perf_counter() - start
            data = self.tracker.stop_task()
            result["kWh"], result["gCO2"] = float(data.energy_consumed), 1000 * float(data.emissions)


def make_tracker(tracker_config: dict | None):
    config = dict(tracker_config or {})
    kind = config.pop("kind", "codecarbon")
    if kind == "none":
        return NullTracker()
    if kind == "codecarbon":
        return CodeCarbonTracker(**config)
    module_name, class_name = kind.split(":")
    return getattr(importlib.import_module(module_name), class_name)(**config)


def measure_repeated(tracker, stage: str, fn: Callable[[], object], repeats: int) -> dict:
    """Run fn `repeats` times inside one measurement and return the cost of ONE call.
    Single fits/predictions last milliseconds, below the tracker's resolution; repeating averages that out."""
    with tracker.measure(stage) as cost:
        for _ in range(repeats):
            fn()
    return {key: value / repeats for key, value in cost.items()}
