"""Practical offline use cases exercising planpatch's diagnosis, joint patching, and rollback."""
from __future__ import annotations

from typing import Any

from .cold_chain_corridor_repatching import (
    SLUG as COLD_CHAIN_SLUG,
    SUMMARY as COLD_CHAIN_SUMMARY,
    TITLE as COLD_CHAIN_TITLE,
    build_default_corridors,
    execute_corridors,
    greedy_per_span_baseline,
    prepare_corridors,
    run_corridor_repatching,
)
from .contingency_scope_audit import (
    SLUG as CONTINGENCY_SLUG,
    SUMMARY as CONTINGENCY_SUMMARY,
    TITLE as CONTINGENCY_TITLE,
    build_default_contingency_suite,
    build_scaled_contingency_workload,
    evaluate_contingency_shock,
    execute_contingency_shocks,
    prepare_contingency_shocks,
    run_contingency_audit,
)
from .field_service_dispatch_recovery import (
    SLUG as DISPATCH_SLUG,
    SUMMARY as DISPATCH_SUMMARY,
    TITLE as DISPATCH_TITLE,
    build_default_incidents,
    execute_dispatch_incidents,
    full_plan_replan_baseline,
    prepare_dispatch_incidents,
    run_dispatch_recovery,
)
from ._common import defensive_copy, require_int

USE_CASE_REGISTRY: tuple[dict[str, Any], ...] = (
    {
        "slug": DISPATCH_SLUG,
        "title": DISPATCH_TITLE,
        "summary": DISPATCH_SUMMARY,
        "module": f"use_cases/{DISPATCH_SLUG}.py",
        "runner": run_dispatch_recovery,
    },
    {
        "slug": COLD_CHAIN_SLUG,
        "title": COLD_CHAIN_TITLE,
        "summary": COLD_CHAIN_SUMMARY,
        "module": f"use_cases/{COLD_CHAIN_SLUG}.py",
        "runner": run_corridor_repatching,
    },
    {
        "slug": CONTINGENCY_SLUG,
        "title": CONTINGENCY_TITLE,
        "summary": CONTINGENCY_SUMMARY,
        "module": f"use_cases/{CONTINGENCY_SLUG}.py",
        "runner": run_contingency_audit,
    },
)


def list_use_cases() -> list[dict[str, str]]:
    """Return fresh metadata dictionaries for all registered practical use cases."""
    return [
        {
            "slug": entry["slug"],
            "title": entry["title"],
            "summary": entry["summary"],
            "module": entry["module"],
        }
        for entry in USE_CASE_REGISTRY
    ]


def run_all_use_cases(
    *,
    budget: int = 5000,
    limit: int = 60,
    seed: int = 42,
    only: str | None = None,
) -> dict[str, Any]:
    """Execute all (or one selected) practical use cases offline and return a JSON-ready payload."""
    budget = require_int(budget, "budget", min_value=0)
    limit = require_int(limit, "limit", min_value=1)
    seed = require_int(seed, "seed", min_value=0)

    selected = list(USE_CASE_REGISTRY)
    if only is not None:
        if not isinstance(only, str) or not only.strip():
            raise ValueError("only must be a non-empty use-case slug")
        selected = [entry for entry in USE_CASE_REGISTRY if entry["slug"] == only]
        if not selected:
            known = ", ".join(entry["slug"] for entry in USE_CASE_REGISTRY)
            raise ValueError(f"unknown use case {only!r}; expected one of: {known}")

    results = [
        entry["runner"](budget=budget, limit=limit, seed=seed)
        for entry in selected
    ]
    return defensive_copy({"use_cases": results})


__all__ = [
    "COLD_CHAIN_SLUG",
    "CONTINGENCY_SLUG",
    "DISPATCH_SLUG",
    "USE_CASE_REGISTRY",
    "build_default_contingency_suite",
    "build_default_corridors",
    "build_default_incidents",
    "build_scaled_contingency_workload",
    "evaluate_contingency_shock",
    "execute_contingency_shocks",
    "execute_corridors",
    "execute_dispatch_incidents",
    "full_plan_replan_baseline",
    "greedy_per_span_baseline",
    "list_use_cases",
    "prepare_contingency_shocks",
    "prepare_corridors",
    "prepare_dispatch_incidents",
    "run_all_use_cases",
    "run_contingency_audit",
    "run_corridor_repatching",
    "run_dispatch_recovery",
]
