"""Adaptive bandit assignment, online AIPW estimation, and anytime-valid inference.

The package is import-lazy: ``adaptive_bandit_inference.reference`` is pure
Python/NumPy and works without the compiled extension, while
``adaptive_bandit_inference.engine`` imports the Rust ``_core`` extension
built by maturin.
"""
from __future__ import annotations

from importlib import import_module
from typing import Any

__version__ = "0.1.0"

_LAZY = {
    "reference": ("adaptive_bandit_inference.reference", None),
    "engine": ("adaptive_bandit_inference.engine", None),
    "analyze": ("adaptive_bandit_inference.analyze", None),
    "run_replications": ("adaptive_bandit_inference.engine", "run_replications"),
    "simulate_reference": ("adaptive_bandit_inference.reference", "simulate_reference"),
    "engine_info": ("adaptive_bandit_inference.engine", "engine_info"),
}

__all__ = ["__version__", *_LAZY]


def __getattr__(name: str) -> Any:
    try:
        module_name, attribute = _LAZY[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    module = import_module(module_name)
    value = module if attribute is None else getattr(module, attribute)
    globals()[name] = value
    return value
