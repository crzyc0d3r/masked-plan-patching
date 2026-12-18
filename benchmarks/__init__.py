"""Offline performance and quality benchmarks for practical planpatch use cases."""
from __future__ import annotations

__all__ = ["run_benchmarks"]


def __getattr__(name: str):
    if name == "run_benchmarks":
        from .bench_use_cases import run_benchmarks

        return run_benchmarks
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
