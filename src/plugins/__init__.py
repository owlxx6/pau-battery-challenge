"""Teammate plugins: one file per idea, src/plugins/<name>.py, auto-discovered.

A plugin file registers models and/or feature sets with the decorators
@register_model (src/models.py) and @register_cycle_features (src/features.py).
See src/plugins/_example.py. Files starting with "_" are not auto-loaded.
"""
import importlib
import pkgutil

_loaded = False


def load_plugins() -> None:
    global _loaded
    if _loaded:
        return
    _loaded = True
    for module in pkgutil.iter_modules(__path__):
        if not module.name.startswith("_"):
            importlib.import_module(f"{__name__}.{module.name}")
