"""Offline benchmark suite for masked-plan-patching practical use cases.

Measures wall-clock latency (time.perf_counter) with pre-validated frozen
fixtures excluded from timed loops, symmetric solution and baseline execution
wrappers, isolated peak memory (tracemalloc in a separate pass), multi-scale
timetable search scaling, and deterministic solution-quality metrics.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import time
import tracemalloc
from typing import Any, Callable, Sequence

from use_cases import (
    COLD_CHAIN_SLUG,
    CONTINGENCY_SLUG,
    DISPATCH_SLUG,
    build_scaled_contingency_workload,
    execute_contingency_shocks,
    execute_corridors,
    execute_dispatch_incidents,
    full_plan_replan_baseline,
    greedy_per_span_baseline,
    prepare_contingency_shocks,
    prepare_corridors,
    prepare_dispatch_incidents,
)

# Minimum budget/limit guaranteeing full convergence of default fixtures & baselines.
_FULL_CONVERGENCE_BUDGET = 500
_FULL_CONVERGENCE_LIMIT = 10


def _require_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}")
    return value


def _percentile(sorted_samples: list[float], pct: float) -> float:
    if not sorted_samples:
        raise ValueError("timing samples must not be empty")
    if len(sorted_samples) == 1:
        return sorted_samples[0]
    pos = (pct / 100.0) * (len(sorted_samples) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_samples[lo]
    frac = pos - lo
    return sorted_samples[lo] + frac * (sorted_samples[hi] - sorted_samples[lo])


def _time_callable(
    fn: Callable[[], Any],
    sanity_check: Callable[[Any], None],
    runs: int,
    warmup: int = 2,
) -> dict[str, float]:
    """Time fn over `runs` iterations after warmup; fixture setup stays outside fn."""
    for _ in range(warmup):
        out = fn()
        sanity_check(out)

    samples_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        out = fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        sanity_check(out)
        samples_ms.append(max(elapsed_ms, 1e-4))

    samples_ms.sort()
    mean_ms = sum(samples_ms) / len(samples_ms)
    p50_ms = _percentile(samples_ms, 50.0)
    p95_ms = max(p50_ms, _percentile(samples_ms, 95.0))
    ops_per_sec = 1000.0 / mean_ms
    return {
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(p50_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "ops_per_sec": round(ops_per_sec, 2),
    }


def _measure_peak_memory_kb(fn: Callable[[], Any]) -> float:
    """Measure isolated peak Python heap allocation in KiB outside timing loops."""
    was_tracing = tracemalloc.is_tracing()
    if was_tracing:
        tracemalloc.stop()
    gc.collect()
    tracemalloc.start()
    try:
        fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        if was_tracing:
            tracemalloc.start()
    return round(max(peak_bytes, 1) / 1024.0, 2)


def _bench_dispatch_recovery(runs: int, seed: int, budget: int, limit: int) -> dict[str, Any]:
    # Pre-validate and freeze fixtures once outside all timed loops.
    prepared = prepare_dispatch_incidents(seed=seed)
    expect_full = budget >= _FULL_CONVERGENCE_BUDGET and limit >= _FULL_CONVERGENCE_LIMIT

    def run_solution() -> dict[str, Any]:
        return execute_dispatch_incidents(
            prepared, budget=budget, limit=limit, seed=seed, include_baseline=False
        )

    def check_solution(out: dict[str, Any]) -> None:
        m = out["metrics"]
        if m["incidents_total"] != 4 or m["protected_bytes_preserved_rate"] != 1.0:
            raise RuntimeError(f"dispatch solution safety invariant failed: {m}")
        if expect_full and (m["repaired_count"] != 3 or m["abstained_count"] != 1):
            raise RuntimeError(f"dispatch solution convergence check failed: {m}")

    def run_baseline() -> dict[str, Any]:
        reports = [
            full_plan_replan_baseline(inc.plan_bytes, inc.world, budget=budget, limit=limit)
            for inc in prepared
        ]
        return copy.deepcopy(
            {
                "incidents_total": len(reports),
                "repaired_count": sum(1 for item in reports if item["status"] == "repaired"),
                "abstained_count": sum(1 for item in reports if item["status"] == "abstained"),
                "incidents": reports,
            }
        )

    def check_baseline(out: dict[str, Any]) -> None:
        if out["incidents_total"] != 4:
            raise RuntimeError(f"dispatch baseline structural check failed: {out}")
        if expect_full and (out["repaired_count"] != 3 or out["abstained_count"] != 1):
            raise RuntimeError(f"dispatch baseline convergence check failed: {out}")

    sol_timing = _time_callable(run_solution, check_solution, runs=runs)
    base_timing = _time_callable(run_baseline, check_baseline, runs=runs)
    peak_kb = _measure_peak_memory_kb(run_solution)
    base_peak_kb = _measure_peak_memory_kb(run_baseline)

    full_eval = execute_dispatch_incidents(
        prepared, budget=budget, limit=limit, seed=seed, include_baseline=True
    )
    qm = copy.deepcopy(full_eval["metrics"])

    return {
        "slug": DISPATCH_SLUG,
        "runs": runs,
        "mean_ms": sol_timing["mean_ms"],
        "p50_ms": sol_timing["p50_ms"],
        "p95_ms": sol_timing["p95_ms"],
        "ops_per_sec": sol_timing["ops_per_sec"],
        "peak_memory_kb": peak_kb,
        "baseline_name": "full_plan_replan_baseline",
        "baseline_mean_ms": base_timing["mean_ms"],
        "baseline_p95_ms": base_timing["p95_ms"],
        "baseline_peak_memory_kb": base_peak_kb,
        "speedup_vs_baseline": round(base_timing["mean_ms"] / sol_timing["mean_ms"], 3),
        "quality_metrics": qm,
    }


def _bench_cold_chain_corridors(runs: int, seed: int, budget: int, limit: int) -> dict[str, Any]:
    prepared = prepare_corridors(seed=seed)
    expect_full = budget >= _FULL_CONVERGENCE_BUDGET and limit >= _FULL_CONVERGENCE_LIMIT

    def run_solution() -> dict[str, Any]:
        return execute_corridors(
            prepared, budget=budget, limit=limit, seed=seed, include_baseline=False
        )

    def check_solution(out: dict[str, Any]) -> None:
        m = out["metrics"]
        if (
            m["corridors_total"] != 3
            or m["intervening_bytes_preserved_rate"] != 1.0
            or m["protected_bytes_preserved_rate"] != 1.0
            or m["crlf_preserved_rate"] != 1.0
        ):
            raise RuntimeError(f"cold-chain solution safety invariant failed: {m}")
        if expect_full and m["joint_success_count"] != 3:
            raise RuntimeError(f"cold-chain solution convergence check failed: {m}")

    def run_baseline() -> dict[str, Any]:
        reports = [
            greedy_per_span_baseline(
                case.plan_bytes, case.world, case.selected_spans, budget=budget, limit=limit
            )
            for case in prepared
        ]
        return copy.deepcopy(
            {
                "corridors_total": len(reports),
                "repaired_count": sum(1 for item in reports if item["status"] == "repaired"),
                "corridors": reports,
            }
        )

    def check_baseline(out: dict[str, Any]) -> None:
        if out["corridors_total"] != 3:
            raise RuntimeError(f"cold-chain baseline structural check failed: {out}")
        if expect_full and out["repaired_count"] != 1:
            raise RuntimeError(f"cold-chain baseline convergence check failed: {out}")

    sol_timing = _time_callable(run_solution, check_solution, runs=runs)
    base_timing = _time_callable(run_baseline, check_baseline, runs=runs)
    peak_kb = _measure_peak_memory_kb(run_solution)
    base_peak_kb = _measure_peak_memory_kb(run_baseline)

    full_eval = execute_corridors(
        prepared, budget=budget, limit=limit, seed=seed, include_baseline=True
    )
    qm = copy.deepcopy(full_eval["metrics"])

    return {
        "slug": COLD_CHAIN_SLUG,
        "runs": runs,
        "mean_ms": sol_timing["mean_ms"],
        "p50_ms": sol_timing["p50_ms"],
        "p95_ms": sol_timing["p95_ms"],
        "ops_per_sec": sol_timing["ops_per_sec"],
        "peak_memory_kb": peak_kb,
        "baseline_name": "greedy_per_span_baseline",
        "baseline_mean_ms": base_timing["mean_ms"],
        "baseline_p95_ms": base_timing["p95_ms"],
        "baseline_peak_memory_kb": base_peak_kb,
        "speedup_vs_baseline": round(base_timing["mean_ms"] / sol_timing["mean_ms"], 3),
        "quality_metrics": qm,
    }


def _bench_contingency_audit(runs: int, seed: int, budget: int, limit: int) -> dict[str, Any]:
    prepared = prepare_contingency_shocks(seed=seed)
    expect_full = budget >= _FULL_CONVERGENCE_BUDGET and limit >= _FULL_CONVERGENCE_LIMIT

    def run_solution() -> dict[str, Any]:
        return execute_contingency_shocks(
            prepared, budget=budget, limit=limit, seed=seed, include_baseline=False
        )

    def check_solution(out: dict[str, Any]) -> None:
        m = out["metrics"]
        if (
            m["shocks_total"] != 7
            or m["protected_bytes_preserved_rate"] != 1.0
            or m["rollback_integrity_rate"] != 1.0
        ):
            raise RuntimeError(f"contingency solution safety invariant failed: {m}")
        if expect_full and m["adaptive_repaired_count"] != 3:
            raise RuntimeError(f"contingency solution convergence check failed: {m}")

    def run_baseline() -> dict[str, Any]:
        return execute_contingency_shocks(
            prepared,
            budget=budget,
            limit=limit,
            seed=seed,
            include_baseline=False,
            allow_escalation=False,
        )

    def check_baseline(out: dict[str, Any]) -> None:
        m = out["metrics"]
        if m["shocks_total"] != 7:
            raise RuntimeError(f"contingency baseline structural check failed: {m}")
        if expect_full and m["adaptive_repaired_count"] != 1:
            raise RuntimeError(f"contingency baseline convergence check failed: {m}")

    sol_timing = _time_callable(run_solution, check_solution, runs=runs)
    base_timing = _time_callable(run_baseline, check_baseline, runs=runs)
    peak_kb = _measure_peak_memory_kb(run_solution)
    base_peak_kb = _measure_peak_memory_kb(run_baseline)

    full_eval = execute_contingency_shocks(
        prepared, budget=budget, limit=limit, seed=seed, include_baseline=True
    )
    qm = copy.deepcopy(full_eval["metrics"])

    # Multi-scale timetable sweep honoring small --runs values (1..10).
    scale_runs = min(runs, 10)
    scaling_rows: list[dict[str, Any]] = []
    scale_expanded_deterministic: dict[str, int] = {}
    for label, extra in (("small", 0), ("medium", 18), ("large", 42)):
        scaled_raw = build_scaled_contingency_workload(extra_routes=extra, seed=seed)
        typed_scaled = prepare_contingency_shocks(scaled_raw, seed=seed, extra_routes=extra)
        total_routes = sum(len(s.world.rides) for s in typed_scaled)

        def _run_scaled(workload=typed_scaled, ex=extra) -> dict[str, Any]:
            return execute_contingency_shocks(
                workload, budget=budget, limit=limit, seed=seed, extra_routes=ex, include_baseline=False
            )

        def _check_scaled(out: dict[str, Any]) -> None:
            m = out["metrics"]
            if m["shocks_total"] != 3 or m["protected_bytes_preserved_rate"] != 1.0 or m["rollback_integrity_rate"] != 1.0:
                raise RuntimeError(f"scaled contingency safety check failed: {m}")
            if expect_full and m["adaptive_repaired_count"] != 3:
                raise RuntimeError(f"scaled contingency convergence check failed: {m}")

        scaled_timing = _time_callable(_run_scaled, _check_scaled, runs=scale_runs, warmup=2)
        det_out = _run_scaled()
        scale_expanded_deterministic[label] = det_out["metrics"]["total_expanded_states"]
        scaling_rows.append(
            {
                "tier": label,
                "extra_routes_per_shock": extra,
                "total_routes": total_routes,
                "runs": scale_runs,
                "mean_ms": scaled_timing["mean_ms"],
                "p95_ms": scaled_timing["p95_ms"],
                "total_expanded_states": det_out["metrics"]["total_expanded_states"],
            }
        )

    qm["scale_expanded_states"] = scale_expanded_deterministic

    return {
        "slug": CONTINGENCY_SLUG,
        "runs": runs,
        "mean_ms": sol_timing["mean_ms"],
        "p50_ms": sol_timing["p50_ms"],
        "p95_ms": sol_timing["p95_ms"],
        "ops_per_sec": sol_timing["ops_per_sec"],
        "peak_memory_kb": peak_kb,
        "baseline_name": "step_scope_only_baseline",
        "baseline_mean_ms": base_timing["mean_ms"],
        "baseline_p95_ms": base_timing["p95_ms"],
        "baseline_peak_memory_kb": base_peak_kb,
        "speedup_vs_baseline": round(base_timing["mean_ms"] / sol_timing["mean_ms"], 3),
        "scaling": scaling_rows,
        "quality_metrics": qm,
    }


def run_benchmarks(
    *,
    runs: int = 20,
    seed: int = 42,
    budget: int = 5000,
    limit: int = 60,
) -> dict[str, Any]:
    """Run all practical use-case benchmarks and return a JSON-serializable report."""
    runs = _require_int(runs, "runs", min_value=1, max_value=500)
    seed = _require_int(seed, "seed", min_value=0)
    budget = _require_int(budget, "budget", min_value=1)
    limit = _require_int(limit, "limit", min_value=1)

    results = [
        _bench_dispatch_recovery(runs=runs, seed=seed, budget=budget, limit=limit),
        _bench_cold_chain_corridors(runs=runs, seed=seed, budget=budget, limit=limit),
        _bench_contingency_audit(runs=runs, seed=seed, budget=budget, limit=limit),
    ]
    return copy.deepcopy(
        {
            "config": {
                "runs": runs,
                "seed": seed,
                "budget": budget,
                "limit": limit,
            },
            "benchmarks": results,
        }
    )


def _format_human(report: dict[str, Any]) -> str:
    cfg = report["config"]
    lines = [
        f"Masked Plan Patching Benchmarks (runs={cfg['runs']}, seed={cfg['seed']}, "
        f"budget={cfg['budget']}, limit={cfg['limit']})",
        "-" * 96,
        f"{'Use Case':34s} {'mean_ms':>9s} {'p50_ms':>9s} {'p95_ms':>9s} {'ops/s':>9s} {'peak_KiB':>9s} {'base_ms':>9s}",
        "-" * 96,
    ]
    for entry in report["benchmarks"]:
        lines.append(
            f"{entry['slug']:34s} "
            f"{entry['mean_ms']:9.3f} "
            f"{entry['p50_ms']:9.3f} "
            f"{entry['p95_ms']:9.3f} "
            f"{entry['ops_per_sec']:9.1f} "
            f"{entry['peak_memory_kb']:9.2f} "
            f"{entry['baseline_mean_ms']:9.3f}"
        )
    lines.append("-" * 96)
    for entry in report["benchmarks"]:
        if "scaling" in entry:
            lines.append(f"Scaling ({entry['slug']}):")
            for row in entry["scaling"]:
                lines.append(
                    f"  {row['tier']:6s} ({row['total_routes']:3d} total routes): "
                    f"mean={row['mean_ms']:.3f} ms, p95={row['p95_ms']:.3f} ms, "
                    f"expanded={row['total_expanded_states']}"
                )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Emit structured JSON benchmark output.")
    parser.add_argument("--runs", type=int, default=20, help="Timed iterations per benchmark (default: 20).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    parser.add_argument("--budget", type=int, default=5000, help="Search state budget (default: 5000).")
    parser.add_argument("--limit", type=int, default=60, help="Replay leaf limit (default: 60).")
    args = parser.parse_args(argv)
    try:
        report = run_benchmarks(
            runs=args.runs,
            seed=args.seed,
            budget=args.budget,
            limit=args.limit,
        )
    except ValueError as exc:
        parser.error(str(exc))

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=True))
    else:
        print(_format_human(report), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
