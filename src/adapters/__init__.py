"""Adapter registry: config["dataset"] = "<name>" loads src/adapters/<name>.py on demand.

Add an adapter by creating src/adapters/<name>.py:

    from src.adapters import register_adapter

    @register_adapter("<name>")
    def load(config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
        ...  # return (measurements, targets), schema in src/load.py

Adapters are imported lazily by name, so committed code never imports a local-only adapter.
"""
import importlib
from collections.abc import Callable

ADAPTERS: dict[str, Callable] = {}


def register_adapter(name: str):
    def decorator(fn: Callable) -> Callable:
        ADAPTERS[name] = fn
        return fn
    return decorator


def get_adapter(name: str) -> Callable:
    if name not in ADAPTERS:
        if not name.isidentifier():
            raise ValueError(f"invalid dataset name {name!r}")
        module = f"src.adapters.{name}"
        try:
            importlib.import_module(module)
        except ModuleNotFoundError as error:
            if error.name != module:  # a dependency of the adapter is missing: show the real error
                raise
            raise ValueError(f"no adapter for dataset {name!r}: expected file src/adapters/{name}.py") from error
    if name not in ADAPTERS:
        raise ValueError(f"src/adapters/{name}.py does not call @register_adapter({name!r})")
    return ADAPTERS[name]
