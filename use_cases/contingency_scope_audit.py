"""Operational timetable contingency audit with adaptive subgoal-scope escalation."""
from __future__ import annotations

from dataclasses import dataclass
import random
from collections.abc import Mapping
from typing import Any

from planpatch.repair import repair
from planpatch.segments import Plan, parse
from planpatch.simulator import Event, Ride, State, World

from ._common import (
    coerce_world,
    defensive_copy,
    materialize_sequence,
    require_identifier,
    require_int,
    require_non_empty_str,
    require_plan_bytes,
    verify_protected_bytes_preserved,
    world_to_dict,
)

SLUG = "contingency_scope_audit"
TITLE = "Timetable Contingency Audit with Adaptive Scope Escalation"
SUMMARY = (
    "Stress-tests a multi-event operations itinerary against timetable delays, corridor closures, "
    "immutable faults, and tight search budgets, escalating capacity-limited steps to enclosing "
    "unprotected subgoals while auditing atomic byte-for-byte rollback."
)

DEFAULT_OPS_PLAN = (
    b"goal day_ops clinic_alpha,clinic_beta {\n"
    b'  subgoal leg_alpha intent "morning transfer corridor to ClinicAlpha" {\n'
    b"    step hop_a ride r_alpha_direct\n"
    b"  }\n"
    b'  fixed step visit_alpha attend clinic_alpha expect "clinic_alpha:ClinicAlpha@09:00"\n'
    b'  subgoal leg_beta intent "midday transfer corridor to ClinicBeta" {\n'
    b"    step hop_b ride r_beta_direct\n"
    b"  }\n"
    b'  fixed step visit_beta attend clinic_beta expect "clinic_beta:ClinicBeta@10:30"\n'
    b"}\n"
)

FIXED_CULPRIT_PLAN = (
    b"goal day_ops clinic_alpha {\n"
    b'  subgoal locked_leg intent "fixed morning charter" {\n'
    b"    fixed step charter_a ride r_alpha_delayed\n"
    b"  }\n"
    b'  fixed step visit_alpha attend clinic_alpha expect "clinic_alpha:ClinicAlpha@09:00"\n'
    b"}\n"
)


@dataclass(frozen=True)
class ContingencyShock:
    """Immutable contingency test case pairing a plan, shocked timetable, and optional budget."""

    shock_id: str
    description: str
    plan_bytes: bytes
    world: World
    budget_override: int | None = None

    def __post_init__(self) -> None:
        sid = require_identifier(self.shock_id, "shock_id")
        desc = require_non_empty_str(self.description, "description")
        raw = require_plan_bytes(self.plan_bytes, "plan_bytes")
        world = coerce_world(self.world, "world")
        b_ovr = (
            None
            if self.budget_override is None
            else require_int(self.budget_override, "budget_override", min_value=0)
        )
        parse(raw)
        object.__setattr__(self, "shock_id", sid)
        object.__setattr__(self, "description", desc)
        object.__setattr__(self, "plan_bytes", raw)
        object.__setattr__(self, "world", world)
        object.__setattr__(self, "budget_override", b_ovr)


def _extra_regional_routes(extra_routes: int, rng: random.Random, prefix: str = "ext") -> list[Ride]:
    """Generate deterministic regional feeder routes across secondary hubs."""
    hubs = ("Depot", "RelayA", "RelayB", "NorthYard", "SouthYard", "WestLoop", "EastLoop")
    rides: list[Ride] = []
    for idx in range(extra_routes):
        orig = hubs[idx % len(hubs)]
        dest = hubs[(idx * 3 + 2) % len(hubs)]
        if dest == orig:
            dest = hubs[(idx + 1) % len(hubs)]
        dep = 485 + (idx * 7) % 140 + rng.randint(0, 6)
        dur = 25 + (idx * 5) % 35 + rng.randint(0, 8)
        arr = min(1435, dep + dur)
        if arr <= dep:
            arr = dep + 15
        rides.append(Ride(f"{prefix}_r_{idx}", orig, dest, dep, arr))
    return rides


def build_default_contingency_suite(seed: int = 42, extra_routes: int = 0) -> list[dict[str, Any]]:
    """Build fresh, isolated contingency shock scenarios covering all repair and rollback modes."""
    seed = require_int(seed, "seed", min_value=0)
    extra_routes = require_int(extra_routes, "extra_routes", min_value=0, max_value=500)
    rng = random.Random(seed)
    events_both = (
        Event("clinic_alpha", "ClinicAlpha", 540, 550),
        Event("clinic_beta", "ClinicBeta", 630, 640),
    )

    def make_world(base_rides: list[Ride], events: tuple[Event, ...], tag: str) -> World:
        rides = list(base_rides) + _extra_regional_routes(extra_routes, rng, prefix=tag)
        rng.shuffle(rides)
        return World(State("Depot", 480), tuple(rides), events)

    # 1. Nominal timetable: plan already satisfies both target events.
    w_nominal = make_world(
        [
            Ride("r_alpha_direct", "Depot", "ClinicAlpha", 480, 520),
            Ride("r_beta_direct", "ClinicAlpha", "ClinicBeta", 555, 600),
        ],
        events_both,
        "nom",
    )

    # 2. Delayed morning direct ride with a 1-hop replacement that fits inside terse step capacity.
    w_step_fit = make_world(
        [
            Ride("r_alpha_direct", "Depot", "ClinicAlpha", 480, 560),
            Ride("r_alpha_fast", "Depot", "ClinicAlpha", 485, 525),
            Ride("r_beta_direct", "ClinicAlpha", "ClinicBeta", 555, 600),
        ],
        events_both,
        "stp",
    )

    # 3. Morning bridge outage: only a 2-hop detour works, exceeding hop_a's 2|R| capacity -> needs subgoal escalation.
    w_morning_escalate = make_world(
        [
            Ride("r_alpha_direct", "Depot", "ClinicAlpha", 480, 560),
            Ride("r_a1", "Depot", "RelayA", 480, 505),
            Ride("r_a2", "RelayA", "ClinicAlpha", 510, 530),
            Ride("r_beta_direct", "ClinicAlpha", "ClinicBeta", 555, 600),
        ],
        events_both,
        "mesc",
    )

    # 4. Afternoon corridor outage: morning leg & visit_alpha stay preserved; hop_b needs 2-hop subgoal escalation.
    w_afternoon_escalate = make_world(
        [
            Ride("r_alpha_direct", "Depot", "ClinicAlpha", 480, 520),
            Ride("r_beta_direct", "ClinicAlpha", "ClinicBeta", 555, 655),
            Ride("r_b1", "ClinicAlpha", "RelayB", 555, 580),
            Ride("r_b2", "RelayB", "ClinicBeta", 585, 610),
        ],
        events_both,
        "aesc",
    )

    # 5. Complete closure of ClinicBeta corridor: infeasible at every scope -> atomic rollback required.
    w_infeasible = make_world(
        [
            Ride("r_alpha_direct", "Depot", "ClinicAlpha", 480, 520),
            Ride("r_beta_direct", "ClinicAlpha", "ClinicBeta", 555, 665),
            Ride("r_b1", "ClinicAlpha", "RelayB", 555, 580),
        ],
        events_both,
        "inf",
    )

    # 6. Fixed charter leg misses ClinicAlpha -> planner must abstain with zero search expansions.
    w_fixed = make_world(
        [
            Ride("r_alpha_delayed", "Depot", "ClinicAlpha", 480, 560),
            Ride("r_alpha_alt", "Depot", "ClinicAlpha", 485, 525),
        ],
        (Event("clinic_alpha", "ClinicAlpha", 540, 550),),
        "fix",
    )

    return [
        {
            "shock_id": "nominal_already_valid",
            "description": "Nominal timetable satisfies both clinic windows without patching.",
            "plan_bytes": DEFAULT_OPS_PLAN,
            "world": world_to_dict(w_nominal),
        },
        {
            "shock_id": "morning_delay_step_fit",
            "description": "Delayed morning ride recovered by 1-hop replacement within step byte capacity.",
            "plan_bytes": DEFAULT_OPS_PLAN,
            "world": world_to_dict(w_step_fit),
        },
        {
            "shock_id": "morning_bridge_outage_escalate",
            "description": "Two-hop morning detour overflows terse step capacity; escalating to leg_alpha recovers.",
            "plan_bytes": DEFAULT_OPS_PLAN,
            "world": world_to_dict(w_morning_escalate),
        },
        {
            "shock_id": "afternoon_corridor_outage_escalate",
            "description": "Two-hop afternoon detour overflows hop_b capacity; escalating to leg_beta preserves morning.",
            "plan_bytes": DEFAULT_OPS_PLAN,
            "world": world_to_dict(w_afternoon_escalate),
        },
        {
            "shock_id": "total_beta_closure_rollback",
            "description": "Unavoidable ClinicBeta closure must roll back byte-for-byte.",
            "plan_bytes": DEFAULT_OPS_PLAN,
            "world": world_to_dict(w_infeasible),
        },
        {
            "shock_id": "fixed_leg_shock_abstention",
            "description": "Delayed fixed charter triggers safe abstention with zero state expansions.",
            "plan_bytes": FIXED_CULPRIT_PLAN,
            "world": world_to_dict(w_fixed),
        },
        {
            "shock_id": "tight_budget_cutoff_rollback",
            "description": "Tight search budget cap (budget=1) stops cleanly and rolls back byte-for-byte.",
            "plan_bytes": DEFAULT_OPS_PLAN,
            "world": world_to_dict(w_morning_escalate),
            "budget_override": 1,
        },
    ]


def build_scaled_contingency_workload(extra_routes: int, seed: int = 42) -> list[dict[str, Any]]:
    """Build a focused repairable contingency workload scaled by extra_routes for scaling benchmarks."""
    extra_routes = require_int(extra_routes, "extra_routes", min_value=0, max_value=500)
    seed = require_int(seed, "seed", min_value=0)
    full = build_default_contingency_suite(seed=seed, extra_routes=extra_routes)
    keep = {"morning_delay_step_fit", "morning_bridge_outage_escalate", "afternoon_corridor_outage_escalate"}
    return [entry for entry in full if entry["shock_id"] in keep]


def _normalize_shock(raw_item: Any, index: int) -> ContingencyShock:
    """Validate and snapshot a contingency shock from a ContingencyShock or mapping."""
    if isinstance(raw_item, ContingencyShock):
        return ContingencyShock(
            require_identifier(raw_item.shock_id, f"shocks[{index}].shock_id"),
            require_non_empty_str(raw_item.description, f"shocks[{index}].description"),
            require_plan_bytes(raw_item.plan_bytes, f"shocks[{index}].plan_bytes"),
            coerce_world(raw_item.world, f"shocks[{index}].world"),
            (
                None
                if raw_item.budget_override is None
                else require_int(
                    raw_item.budget_override, f"shocks[{index}].budget_override", min_value=0
                )
            ),
        )

    if not isinstance(raw_item, Mapping):
        raise ValueError(f"shocks[{index}] must be a ContingencyShock or mapping")

    sid = require_identifier(raw_item.get("shock_id"), f"shocks[{index}].shock_id")
    desc = require_non_empty_str(raw_item.get("description"), f"shocks[{index}].description")
    plan_val = raw_item.get("plan_bytes")
    if plan_val is None and "plan_text" in raw_item:
        plan_text = require_non_empty_str(raw_item.get("plan_text"), f"shocks[{index}].plan_text")
        plan_bytes = plan_text.encode("utf-8")
    else:
        plan_bytes = require_plan_bytes(plan_val, f"shocks[{index}].plan_bytes")
    world = coerce_world(raw_item.get("world"), f"shocks[{index}].world")
    b_raw = raw_item.get("budget_override")
    b_ovr = None if b_raw is None else require_int(b_raw, f"shocks[{index}].budget_override", min_value=0)
    return ContingencyShock(sid, desc, plan_bytes, world, b_ovr)


def prepare_contingency_shocks(
    shocks: Any = None,
    *,
    seed: int = 42,
    extra_routes: int = 0,
) -> tuple[ContingencyShock, ...]:
    """Validate and freeze contingency shocks once (useful for symmetric benchmarking)."""
    seed = require_int(seed, "seed", min_value=0)
    extra_routes = require_int(extra_routes, "extra_routes", min_value=0, max_value=500)
    raw_list = (
        build_default_contingency_suite(seed=seed, extra_routes=extra_routes)
        if shocks is None
        else materialize_sequence(shocks, "shocks", allow_empty=False)
    )
    parsed: list[ContingencyShock] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw_list):
        s = _normalize_shock(item, idx)
        if s.shock_id in seen_ids:
            raise ValueError(f"shocks contains duplicate shock_id {s.shock_id!r}")
        seen_ids.add(s.shock_id)
        parsed.append(s)
    return tuple(parsed)


def _find_escalated_subgoals(plan: Plan, diagnosed_keys: list[str]) -> list[str]:
    """Return smallest enclosing unprotected subgoal ancestor(s) for step-level diagnosed keys."""
    escalated: list[str] = []
    seen: set[str] = set()
    for key in diagnosed_keys:
        if "." in key:
            continue
        node = plan.nodes.get(key)
        if node is None:
            continue
        cur_parent = node.parent
        while cur_parent:
            anc = plan.nodes[cur_parent]
            if anc.kind == "subgoal" and not anc.protected():
                if anc.span.capacity > node.span.capacity and anc.name not in seen:
                    seen.add(anc.name)
                    escalated.append(anc.name)
                break
            cur_parent = anc.parent
    return escalated


def _evaluate_prepared_shock(
    shock: ContingencyShock,
    *,
    budget: int,
    limit: int,
    allow_escalation: bool,
) -> dict[str, Any]:
    """Internal evaluator for already-validated ContingencyShock instances."""
    eff_budget = budget if shock.budget_override is None else shock.budget_override
    step_res = repair(shock.plan_bytes, shock.world, budget=eff_budget, limit=limit)
    before_trace = step_res.before
    diagnosed = list(step_res.selected)
    original_plan = parse(shock.plan_bytes)

    final_res = step_res
    resolution_mode = (
        "already_valid"
        if step_res.status == "already_valid"
        else ("step_scope" if step_res.status == "repaired" else step_res.status)
    )
    total_expanded = step_res.expanded
    escalated_candidates: list[str] = []

    if allow_escalation and step_res.status == "infeasible" and diagnosed:
        escalated_candidates = _find_escalated_subgoals(original_plan, diagnosed)
        if escalated_candidates:
            # Passing both ancestor subgoal and original diagnosed keys exercises ancestor-wins collapsing.
            combined_keys = escalated_candidates + diagnosed
            rem_budget = max(0, eff_budget - step_res.expanded)
            esc_res = repair(
                shock.plan_bytes,
                shock.world,
                selected=combined_keys,
                budget=rem_budget,
                limit=limit,
            )
            total_expanded += esc_res.expanded
            if esc_res.status == "repaired":
                final_res = esc_res
                resolution_mode = "subgoal_escalated"
            else:
                final_res = esc_res
                resolution_mode = esc_res.status

    protected_ok, mismatches = verify_protected_bytes_preserved(original_plan, final_res.data)
    rollback_required = final_res.status in ("infeasible", "abstained", "budget_exhausted")
    rollback_exact = final_res.data == shock.plan_bytes
    rollback_valid = (
        rollback_exact and final_res.changed_tokens == 0 and final_res.completed_preserved == 1.0
        if rollback_required
        else True
    )
    goal_reached = final_res.after.status == "goal"

    return {
        "shock_id": shock.shock_id,
        "description": shock.description,
        "effective_budget": eff_budget,
        "initial_status": before_trace.status,
        "diagnosed_keys": diagnosed,
        "escalated_subgoals": escalated_candidates,
        "selected_spans": list(final_res.selected),
        "step_scope_status": step_res.status,
        "status": final_res.status,
        "resolution_mode": resolution_mode,
        "goal_reached": goal_reached,
        "expanded_states": total_expanded,
        "changed_tokens": final_res.changed_tokens,
        "completed_preserved": round(final_res.completed_preserved, 4),
        "protected_bytes_preserved": protected_ok,
        "protected_mismatches": list(mismatches),
        "rollback_required": rollback_required,
        "rollback_exact": rollback_exact,
        "rollback_valid": rollback_valid,
        "repaired_actions": [f"{r.action.kind}:{r.action.arg}" for r in final_res.after.records],
    }


def evaluate_contingency_shock(
    shock: ContingencyShock | Mapping[str, Any],
    *,
    budget: int = 5000,
    limit: int = 60,
    allow_escalation: bool = True,
) -> dict[str, Any]:
    """Run step-scope repair and optional ancestor subgoal escalation with full rollback audit."""
    budget = require_int(budget, "budget", min_value=0)
    limit = require_int(limit, "limit", min_value=1)
    if not isinstance(allow_escalation, bool):
        raise ValueError(f"allow_escalation must be a bool, got {type(allow_escalation).__name__}")
    validated = _normalize_shock(shock, 0)
    return _evaluate_prepared_shock(
        validated,
        budget=budget,
        limit=limit,
        allow_escalation=allow_escalation,
    )


def execute_contingency_shocks(
    prepared_shocks: tuple[ContingencyShock, ...],
    *,
    budget: int = 5000,
    limit: int = 60,
    seed: int = 42,
    extra_routes: int = 0,
    include_baseline: bool = True,
    allow_escalation: bool = True,
) -> dict[str, Any]:
    """Execute contingency audit on pre-validated ContingencyShock tuples."""
    budget = require_int(budget, "budget", min_value=0)
    limit = require_int(limit, "limit", min_value=1)
    seed = require_int(seed, "seed", min_value=0)
    extra_routes = require_int(extra_routes, "extra_routes", min_value=0, max_value=500)
    if not isinstance(include_baseline, bool):
        raise ValueError(f"include_baseline must be a bool, got {type(include_baseline).__name__}")
    if not isinstance(allow_escalation, bool):
        raise ValueError(f"allow_escalation must be a bool, got {type(allow_escalation).__name__}")
    seq = materialize_sequence(prepared_shocks, "prepared_shocks", allow_empty=False)
    seen_ids: set[str] = set()
    for idx, item in enumerate(seq):
        if not isinstance(item, ContingencyShock):
            raise ValueError(
                f"prepared_shocks[{idx}] must be a ContingencyShock, got {type(item).__name__}"
            )
        if item.shock_id in seen_ids:
            raise ValueError(
                f"prepared_shocks contains duplicate shock_id {item.shock_id!r}"
            )
        seen_ids.add(item.shock_id)
    prepared_shocks = seq
    reports: list[dict[str, Any]] = []
    adaptive_repaired = 0
    step_only_repaired = 0
    escalated_recoveries = 0
    already_valid_count = 0
    rollback_checked = 0
    rollback_ok = 0
    protected_ok = 0
    total_expanded = 0
    baseline_total_expanded = 0
    broken_shocks = 0

    for shock in prepared_shocks:
        adaptive = _evaluate_prepared_shock(
            shock, budget=budget, limit=limit, allow_escalation=allow_escalation
        )
        total_expanded += adaptive["expanded_states"]
        if adaptive["initial_status"] != "goal":
            broken_shocks += 1
        if adaptive["status"] == "already_valid":
            already_valid_count += 1
        elif adaptive["status"] == "repaired":
            adaptive_repaired += 1
            if adaptive["resolution_mode"] == "subgoal_escalated":
                escalated_recoveries += 1
        if adaptive["protected_bytes_preserved"]:
            protected_ok += 1
        if adaptive["rollback_required"]:
            rollback_checked += 1
            if adaptive["rollback_valid"]:
                rollback_ok += 1

        if include_baseline:
            base = _evaluate_prepared_shock(shock, budget=budget, limit=limit, allow_escalation=False)
            baseline_total_expanded += base["expanded_states"]
            if base["status"] == "repaired":
                step_only_repaired += 1
            adaptive["baseline_step_only"] = {
                "status": base["status"],
                "expanded_states": base["expanded_states"],
                "changed_tokens": base["changed_tokens"],
                "rollback_valid": base["rollback_valid"],
            }

        reports.append(adaptive)

    n = len(prepared_shocks)
    denom_broken = broken_shocks if broken_shocks > 0 else 1
    metrics: dict[str, Any] = {
        "shocks_total": n,
        "already_valid_count": already_valid_count,
        "broken_shocks_total": broken_shocks,
        "adaptive_repaired_count": adaptive_repaired,
        "escalated_recoveries": escalated_recoveries,
        "adaptive_recovery_rate": round(adaptive_repaired / denom_broken, 4) if broken_shocks else 1.0,
        "rollback_checked_count": rollback_checked,
        "rollback_integrity_rate": round(rollback_ok / rollback_checked, 4) if rollback_checked else 1.0,
        "protected_bytes_preserved_rate": round(protected_ok / n, 4),
        "total_expanded_states": total_expanded,
    }
    if include_baseline:
        metrics.update(
            {
                "step_only_repaired_count": step_only_repaired,
                "step_only_recovery_rate": round(step_only_repaired / denom_broken, 4) if broken_shocks else 1.0,
                "escalation_gain_count": adaptive_repaired - step_only_repaired,
                "baseline_total_expanded_states": baseline_total_expanded,
            }
        )

    payload = {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": metrics,
        "result": {
            "seed": seed,
            "budget": budget,
            "limit": limit,
            "extra_routes": extra_routes,
            "shocks": reports,
        },
    }
    return defensive_copy(payload)


def run_contingency_audit(
    shocks: Any = None,
    *,
    budget: int = 5000,
    limit: int = 60,
    seed: int = 42,
    extra_routes: int = 0,
    include_baseline: bool = True,
) -> dict[str, Any]:
    """Run adaptive scope-escalating contingency audit and compare with step-scope-only repair."""
    budget = require_int(budget, "budget", min_value=0)
    limit = require_int(limit, "limit", min_value=1)
    seed = require_int(seed, "seed", min_value=0)
    extra_routes = require_int(extra_routes, "extra_routes", min_value=0, max_value=500)
    if not isinstance(include_baseline, bool):
        raise ValueError(f"include_baseline must be a bool, got {type(include_baseline).__name__}")
    prepared = prepare_contingency_shocks(shocks, seed=seed, extra_routes=extra_routes)
    return execute_contingency_shocks(
        prepared,
        budget=budget,
        limit=limit,
        seed=seed,
        extra_routes=extra_routes,
        include_baseline=include_baseline,
    )
