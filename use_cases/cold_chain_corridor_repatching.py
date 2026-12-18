"""Coupled multi-span cold-chain corridor repatching across immutable checkpoints."""
from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
import random
from collections.abc import Mapping
from typing import Any

from planpatch.repair import alternatives, render, repair, schedule
from planpatch.segments import Plan, Span, assemble, encode, parse
from planpatch.simulator import Event, Ride, State, Trace, World, execute, observation, replay, transition

from ._common import (
    coerce_world,
    defensive_copy,
    materialize_sequence,
    require_identifier,
    require_int,
    require_non_empty_str,
    require_plan_bytes,
    require_unique_strings,
    verify_protected_bytes_preserved,
    world_to_dict,
)

SLUG = "cold_chain_corridor_repatching"
TITLE = "Coupled Multi-Span Cold-Chain Corridor Repatching"
SUMMARY = (
    "Jointly repairs disjoint pre-audit and post-audit cold-chain transit spans across "
    "immutable UTF-8 thermal checkpoints, escaping locally-earlier dead ends and suboptimal "
    "traps that defeat greedy per-span repair."
)


@dataclass(frozen=True)
class CorridorCase:
    """Immutable coupled multi-span logistics corridor scenario."""

    corridor_id: str
    description: str
    plan_bytes: bytes
    world: World
    selected_spans: tuple[str, ...]
    preserved_markers: tuple[bytes, ...]
    preserve_crlf: bool

    def __post_init__(self) -> None:
        cid = require_identifier(self.corridor_id, "corridor_id")
        desc = require_non_empty_str(self.description, "description")
        raw = require_plan_bytes(self.plan_bytes, "plan_bytes")
        world = coerce_world(self.world, "world")
        selected = require_unique_strings(self.selected_spans, "selected_spans", allow_empty=False)
        markers = tuple(
            require_plan_bytes(m, f"preserved_markers[{j}]")
            for j, m in enumerate(
                materialize_sequence(self.preserved_markers, "preserved_markers", allow_empty=True)
            )
        )
        if not isinstance(self.preserve_crlf, bool):
            raise ValueError("preserve_crlf must be a bool")
        for j, m in enumerate(markers):
            if m not in raw:
                raise ValueError(f"preserved_markers[{j}] does not appear in plan_bytes")
        plan = parse(raw)
        plan.select(selected)
        object.__setattr__(self, "corridor_id", cid)
        object.__setattr__(self, "description", desc)
        object.__setattr__(self, "plan_bytes", raw)
        object.__setattr__(self, "world", world)
        object.__setattr__(self, "selected_spans", selected)
        object.__setattr__(self, "preserved_markers", markers)


def _seeded_regional_spurs(rng: random.Random, prefix: str, hub: str) -> list[Ride]:
    """Add deterministic late/spur rides so the joint search explores a realistic timetable."""
    spurs: list[Ride] = []
    for idx in range(4):
        dep = 740 + idx * 25 + rng.randint(0, 10)
        arr = dep + 30 + rng.randint(5, 15)
        spurs.append(Ride(f"{prefix}_spur_{idx}", hub, f"{prefix}_Annex_{idx}", dep, min(1435, arr)))
    return spurs


def build_default_corridors(seed: int = 42) -> list[dict[str, Any]]:
    """Build fresh, isolated default coupled cold-chain corridor scenarios for a given seed."""
    seed = require_int(seed, "seed", min_value=0)
    rng = random.Random(seed)

    # 1. Two disjoint spans across a CRLF + UTF-8 thermal hold.
    #    Locally earliest outbound ride (fast_trap -> NorthPier@08:25) dead-ends after the 09:00 audit.
    marker_alpine = (
        '  \t fixed   step   thermal_hold wait 09:00 intent "Batch #402 — Zürich 2–8°C"  \r\n'
    ).encode("utf-8")
    plan_alpine = (
        b"goal deliver lab_handoff {\r\n"
        b'  subgoal outbound_leg intent "pre-audit shuttle to regional cold hub" {\r\n'
        b'    step leg_out ride broken_north intent "fast northern express shuttle toward NorthPier"\r\n'
        b"  }\r\n"
        + marker_alpine
        + b'  subgoal final_mile intent "post-audit express transfer to hospital lab" {\r\n'
        b'    step leg_in ride cancelled_link intent "direct regional courier shuttle to hospital LabWest"\r\n'
        b"  }\r\n"
        b'  fixed step delivery attend lab_handoff expect "lab_handoff:LabWest@10:15"\r\n'
        b"}\r\n"
    )
    rides_alpine = [
        Ride("broken_north", "BaselDepot", "StalledSiding", 480, 555),
        Ride("fast_trap", "BaselDepot", "NorthPier", 480, 505),
        Ride("north_late", "NorthPier", "LabWest", 545, 640),
        Ride("cold_corridor", "BaselDepot", "ColdHub", 485, 525),
        Ride("cold_hop_1", "ColdHub", "ClinicJunction", 550, 575),
        Ride("cold_hop_2", "ClinicJunction", "LabWest", 580, 605),
    ] + _seeded_regional_spurs(rng, "alp", "ColdHub")
    rng.shuffle(rides_alpine)
    world_alpine = World(
        State("BaselDepot", 480),
        tuple(rides_alpine),
        (Event("lab_handoff", "LabWest", 615, 625),),
    )

    # 2. Three disjoint spans separated by two immutable UTF-8 customs/cryo holds.
    #    Both span 1 and span 2 have locally-earlier dead ends requiring 3-way joint coordination.
    marker_seal1 = (
        '  fixed step audit_1 wait 08:30 intent "Seal #1 — Genève −20°C"\n'
    ).encode("utf-8")
    marker_seal2 = (
        '  fixed step audit_2 wait 10:00 intent "Seal #2 — Malmö −20°C"\n'
    ).encode("utf-8")
    plan_cryo = (
        b"goal cryo_delivery cryo_lab {\n"
        b'  step leg_1 ride broken_1 intent "first cryo transfer from origin depot"\n'
        + marker_seal1
        + b'  step leg_2 ride broken_2 intent "mid-corridor intermodal cryo transfer"\n'
        + marker_seal2
        + b'  step leg_3 ride broken_3 intent "final cryo shuttle into destination lab"\n'
        b'  fixed step cryo_handoff attend cryo_lab expect "cryo_lab:CryoLab@11:00"\n'
        b"}\n"
    )
    rides_cryo = [
        Ride("broken_1", "OriginDepot", "ClosedYard", 455, 520),
        Ride("early_alpha", "OriginDepot", "AlphaPort", 455, 475),
        Ride("alpha_dead", "AlphaPort", "DeadPier", 520, 560),
        Ride("via_beta", "OriginDepot", "BetaPort", 460, 495),
        Ride("beta_fast", "BetaPort", "GammaTrap", 515, 540),
        Ride("gamma_late", "GammaTrap", "CryoLab", 615, 720),
        Ride("beta_to_delta", "BetaPort", "DeltaDock", 525, 580),
        Ride("delta_express", "DeltaDock", "CryoLab", 610, 650),
    ] + _seeded_regional_spurs(rng, "cryo", "BetaPort")
    rng.shuffle(rides_cryo)
    world_cryo = World(
        State("OriginDepot", 450),
        tuple(rides_cryo),
        (Event("cryo_lab", "CryoLab", 660, 675),),
    )

    # 3. Non-dead-end suboptimal trap: greedy per-span repair succeeds with 3 inserted actions
    #    (sprint_east + 2 hops), whereas joint multi-span repair finds a 2-action global optimum
    #    (direct_west + west_express) arriving 18 minutes earlier.
    marker_plasma = (
        '  fixed step cooler_check wait 09:00 intent "Plasma Pack #77 — Köln 4°C"\n'
    ).encode("utf-8")
    plan_plasma = (
        b"goal plasma_run plasma_drop {\n"
        b'  subgoal inbound intent "initial transfer from central blood bank" {\n'
        b'    step leg_first ride broken_bank intent "initial blood bank courier leg"\n'
        b"  }\n"
        + marker_plasma
        + b'  subgoal outbound intent "post-check courier leg to metro hospital" {\n'
        b'    step leg_second ride broken_hosp intent "express transfer into MetroHospital terminal"\n'
        b"  }\n"
        b'  fixed step clinic_drop attend plasma_drop expect "plasma_drop:MetroHospital@10:00"\n'
        b"}\n"
    )
    rides_plasma = [
        Ride("broken_bank", "BloodBank", "UnusedDock", 480, 555),
        Ride("sprint_east", "BloodBank", "EastSwitch", 480, 500),
        Ride("east_hop_a", "EastSwitch", "MidYard", 545, 570),
        Ride("east_hop_b", "MidYard", "MetroHospital", 575, 598),
        Ride("direct_west", "BloodBank", "WestDock", 485, 525),
        Ride("west_express", "WestDock", "MetroHospital", 550, 580),
    ] + _seeded_regional_spurs(rng, "pls", "WestDock")
    rng.shuffle(rides_plasma)
    world_plasma = World(
        State("BloodBank", 480),
        tuple(rides_plasma),
        (Event("plasma_drop", "MetroHospital", 600, 630),),
    )

    return [
        {
            "corridor_id": "alpine_biologics_corridor",
            "description": "Two-span CRLF corridor across UTF-8 thermal hold with locally-earlier dead end.",
            "plan_bytes": plan_alpine,
            "world": world_to_dict(world_alpine),
            "selected_spans": ["leg_in", "leg_out"],
            "preserved_markers": [marker_alpine],
            "preserve_crlf": True,
        },
        {
            "corridor_id": "dual_checkpoint_cryo_chain",
            "description": "Three-span corridor across two UTF-8 cryo holds with nested dead ends.",
            "plan_bytes": plan_cryo,
            "world": world_to_dict(world_cryo),
            "selected_spans": ["leg_3", "leg_1", "leg_2"],
            "preserved_markers": [marker_seal1, marker_seal2],
            "preserve_crlf": False,
        },
        {
            "corridor_id": "regional_plasma_relay",
            "description": "Two-span corridor where greedy succeeds suboptimally (3 actions) vs joint (2 actions).",
            "plan_bytes": plan_plasma,
            "world": world_to_dict(world_plasma),
            "selected_spans": ["leg_second", "leg_first"],
            "preserved_markers": [marker_plasma],
            "preserve_crlf": False,
        },
    ]


def _normalize_corridor(raw_item: Any, index: int) -> CorridorCase:
    """Validate and snapshot a corridor case from a CorridorCase or mapping."""
    if isinstance(raw_item, CorridorCase):
        cid = require_identifier(raw_item.corridor_id, f"corridors[{index}].corridor_id")
        desc = require_non_empty_str(raw_item.description, f"corridors[{index}].description")
        plan_bytes = require_plan_bytes(raw_item.plan_bytes, f"corridors[{index}].plan_bytes")
        world = coerce_world(raw_item.world, f"corridors[{index}].world")
        selected = require_unique_strings(
            raw_item.selected_spans, f"corridors[{index}].selected_spans", allow_empty=False
        )
        markers = tuple(
            require_plan_bytes(m, f"corridors[{index}].preserved_markers[{j}]")
            for j, m in enumerate(
                materialize_sequence(
                    raw_item.preserved_markers, f"corridors[{index}].preserved_markers", allow_empty=True
                )
            )
        )
        if not isinstance(raw_item.preserve_crlf, bool):
            raise ValueError(f"corridors[{index}].preserve_crlf must be a bool")
        for j, m in enumerate(markers):
            if m not in plan_bytes:
                raise ValueError(
                    f"corridors[{index}].preserved_markers[{j}] does not appear in plan_bytes"
                )
        plan = parse(plan_bytes)
        plan.select(selected)
        return CorridorCase(cid, desc, plan_bytes, world, selected, markers, raw_item.preserve_crlf)

    if not isinstance(raw_item, Mapping):
        raise ValueError(f"corridors[{index}] must be a CorridorCase or mapping")

    cid = require_identifier(raw_item.get("corridor_id"), f"corridors[{index}].corridor_id")
    desc = require_non_empty_str(raw_item.get("description"), f"corridors[{index}].description")
    plan_val = raw_item.get("plan_bytes")
    if plan_val is None and "plan_text" in raw_item:
        plan_text = require_non_empty_str(raw_item.get("plan_text"), f"corridors[{index}].plan_text")
        plan_bytes = plan_text.encode("utf-8")
    else:
        plan_bytes = require_plan_bytes(plan_val, f"corridors[{index}].plan_bytes")
    world = coerce_world(raw_item.get("world"), f"corridors[{index}].world")
    selected = require_unique_strings(
        raw_item.get("selected_spans"), f"corridors[{index}].selected_spans", allow_empty=False
    )
    raw_markers = raw_item.get("preserved_markers", ())
    marker_seq = materialize_sequence(
        raw_markers, f"corridors[{index}].preserved_markers", allow_empty=True
    )
    markers_list: list[bytes] = []
    for j, m in enumerate(marker_seq):
        if isinstance(m, str):
            m_bytes = require_non_empty_str(m, f"corridors[{index}].preserved_markers[{j}]").encode("utf-8")
        else:
            m_bytes = require_plan_bytes(m, f"corridors[{index}].preserved_markers[{j}]")
        if m_bytes not in plan_bytes:
            raise ValueError(
                f"corridors[{index}].preserved_markers[{j}] does not appear in plan_bytes"
            )
        markers_list.append(m_bytes)
    preserve_crlf = raw_item.get("preserve_crlf", False)
    if not isinstance(preserve_crlf, bool):
        raise ValueError(f"corridors[{index}].preserve_crlf must be a bool")
    plan = parse(plan_bytes)
    plan.select(selected)
    return CorridorCase(cid, desc, plan_bytes, world, selected, tuple(markers_list), preserve_crlf)


def prepare_corridors(
    corridors: Any = None,
    *,
    seed: int = 42,
) -> tuple[CorridorCase, ...]:
    """Validate and freeze corridor cases once (useful for symmetric benchmarking)."""
    seed = require_int(seed, "seed", min_value=0)
    raw_list = (
        build_default_corridors(seed=seed)
        if corridors is None
        else materialize_sequence(corridors, "corridors", allow_empty=False)
    )
    parsed: list[CorridorCase] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw_list):
        case = _normalize_corridor(item, idx)
        if case.corridor_id in seen_ids:
            raise ValueError(f"corridors contains duplicate corridor_id {case.corridor_id!r}")
        seen_ids.add(case.corridor_id)
        parsed.append(case)
    return tuple(parsed)


def _count_inserted_actions(
    initial_plan: Plan,
    selected_spans: list[Span],
    trace: Trace,
) -> int:
    """Count executed steps generated inside selected spans (excluding all unselected original leaves)."""
    unselected_leaves = {
        leaf.name
        for leaf in initial_plan.leaves
        if not any(s.start <= leaf.span.start and leaf.span.end <= s.end for s in selected_spans)
    }
    return sum(1 for rec in trace.records if rec.step not in unselected_leaves)


def _contains_ride(node: Any) -> bool:
    """Return True if node or any nested descendant leaf is a ride step."""
    if node.action is not None and node.action.kind == "ride":
        return True
    return any(_contains_ride(child) for child in node.children)


def _greedy_fill_single_prefix_span(
    plan_bytes: bytes,
    world: World,
    span_key: str,
    next_span_key: str,
    *,
    budget: int,
    limit: int,
) -> tuple[bytes | None, str, int, int]:
    """Repair one upstream structural node span independently up to the next structural gap."""
    plan = parse(plan_bytes)
    spans = plan.select([span_key, next_span_key])
    target_span = next(s for s in spans if s.key == span_key)
    program = schedule(plan, spans)
    stop_idx = next(
        idx for idx, part in enumerate(program) if isinstance(part, Span) and part.key == next_span_key
    )
    prefix = program[:stop_idx]
    target_node = plan.nodes[target_span.key]
    require_ride = _contains_ride(target_node)

    frontier: list[tuple[tuple[int, int, tuple[str, ...]], int, tuple[Any, ...], State, int, int, int, int, tuple[Any, ...]]] = []
    best: dict[tuple[Any, ...], tuple[int, int, tuple[str, ...]]] = {}
    serial = count()
    expanded = 0

    def push(
        state: State,
        arrival: int,
        pos: int,
        inserted: int,
        executed: int,
        routes: tuple[str, ...],
        actions: tuple[Any, ...],
        used: int,
    ) -> None:
        rank = (inserted, arrival, routes)
        key = (pos, state, arrival, executed, used, len(actions), len(routes))
        if key not in best or rank < best[key]:
            best[key] = rank
            heappush(frontier, (rank, next(serial), key, state, arrival, pos, inserted, executed, actions))

    push(world.initial, world.initial.time, 0, 0, 0, (), (), 0)

    while frontier:
        rank, _, key, state, arrival, pos, inserted, executed, actions = heappop(frontier)
        if best[key] != rank:
            continue
        if expanded >= budget:
            return None, "budget_exhausted", expanded, 0
        expanded += 1
        if pos == len(prefix):
            payload = render(plan, target_span, actions)
            try:
                encoded = {target_span.key: encode(target_span, payload)}
                patched = assemble(plan, [target_span], encoded)
                parse(patched)
            except ValueError:
                continue
            return patched, "repaired", expanded, len(actions)

        part = prefix[pos]
        if not isinstance(part, Span):
            if executed >= limit:
                continue
            record = execute(world, state, part)
            if record.failure:
                continue
            next_arr = record.after.time if part.action.kind == "ride" else arrival
            push(record.after, next_arr, pos + 1, inserted, executed + 1, rank[2], actions, 0)
            continue

        # Close this single upstream span (require at least one ride when replacing a transit leg).
        has_ride = any(a.kind == "ride" for a, _ in actions)
        if not require_ride or has_ride:
            push(state, arrival, pos + 1, inserted, executed, rank[2], actions, 0)
        if executed >= limit:
            continue
        for action in alternatives(world, state):
            after, failure = transition(world, state, action)
            if failure:
                continue
            next_actions = actions + ((action, observation(after, action)),)
            used = len(render(plan, part, next_actions))
            if used >= part.capacity:
                continue
            is_ride = action.kind == "ride"
            push(
                after,
                after.time if is_ride else arrival,
                pos,
                inserted + 1,
                executed + 1,
                rank[2] + ((str(action.arg),) if is_ride else ()),
                next_actions,
                used,
            )

    return None, "infeasible", expanded, 0


def greedy_per_span_baseline(
    plan_bytes: bytes,
    world: World,
    selected_spans: Any,
    *,
    budget: int = 5000,
    limit: int = 60,
) -> dict[str, Any]:
    """Fair greedy sequential baseline: repairs node spans one-by-one without lookahead across barriers."""
    plan_bytes = require_plan_bytes(plan_bytes, "plan_bytes")
    world = coerce_world(world, "world")
    keys = require_unique_strings(selected_spans, "selected_spans", allow_empty=False)
    budget = require_int(budget, "budget", min_value=0)
    limit = require_int(limit, "limit", min_value=1)

    initial_plan = parse(plan_bytes)
    normalized_spans = initial_plan.select(keys)
    ordered_keys = [s.key for s in normalized_spans]

    # Short-circuit already-valid plans consistently with planpatch.repair.
    before = replay(initial_plan, world, limit)
    if before.status == "goal":
        return {
            "status": "already_valid",
            "expanded_states": 0,
            "inserted_actions": 0,
            "final_ride_arrival": max(
                (r.after.time for r in before.records if r.action.kind == "ride"),
                default=world.initial.time,
            ),
            "plan": plan_bytes.decode("utf-8"),
        }

    # Partition structural node spans from .intent field spans (which do not appear in schedule()).
    intent_keys = [k for k in ordered_keys if k.endswith(".intent")]
    node_keys = [k for k in ordered_keys if not k.endswith(".intent")]

    if len(node_keys) <= 1:
        single = repair(plan_bytes, world, ordered_keys, budget=budget, limit=limit)
        inserted_single = (
            _count_inserted_actions(initial_plan, normalized_spans, single.after)
            if single.status == "repaired"
            else 0
        )
        return {
            "status": single.status,
            "expanded_states": single.expanded,
            "inserted_actions": inserted_single,
            "final_ride_arrival": (
                max(
                    (r.after.time for r in single.after.records if r.action.kind == "ride"),
                    default=world.initial.time,
                )
                if single.status == "repaired"
                else None
            ),
            "plan": single.data.decode("utf-8"),
        }

    current_bytes = plan_bytes
    total_expanded = 0
    for idx in range(len(node_keys) - 1):
        rem_budget = max(0, budget - total_expanded)
        patched, step_status, exp, _ = _greedy_fill_single_prefix_span(
            current_bytes,
            world,
            node_keys[idx],
            node_keys[idx + 1],
            budget=rem_budget,
            limit=limit,
        )
        total_expanded += exp
        if patched is None:
            return {
                "status": step_status,
                "expanded_states": total_expanded,
                "inserted_actions": 0,
                "final_ride_arrival": None,
                "plan": plan_bytes.decode("utf-8"),
            }
        current_bytes = patched

    rem_budget = max(0, budget - total_expanded)
    final_selection = [node_keys[-1]] + intent_keys
    final_res = repair(current_bytes, world, final_selection, budget=rem_budget, limit=limit)
    total_expanded += final_res.expanded

    if final_res.status == "already_valid":
        # Upstream span edits already satisfied the goal; preserve current_bytes and clear any .intent spans.
        repaired_bytes = current_bytes
        if intent_keys:
            cur_plan = parse(repaired_bytes)
            i_spans = cur_plan.select(intent_keys)
            i_encoded = {s.key: encode(s, b'""') for s in i_spans}
            repaired_bytes = assemble(cur_plan, i_spans, i_encoded)
        final_plan = parse(repaired_bytes)
        final_trace = replay(final_plan, world, limit)
        if final_trace.status != "goal":
            return {
                "status": "infeasible",
                "expanded_states": total_expanded,
                "inserted_actions": 0,
                "final_ride_arrival": None,
                "plan": plan_bytes.decode("utf-8"),
            }
        inserted_total = _count_inserted_actions(initial_plan, normalized_spans, final_trace)
        final_ride_arrival = max(
            (r.after.time for r in final_trace.records if r.action.kind == "ride"),
            default=world.initial.time,
        )
        return {
            "status": "repaired",
            "expanded_states": total_expanded,
            "inserted_actions": inserted_total,
            "final_ride_arrival": final_ride_arrival,
            "plan": final_plan.raw.decode("utf-8"),
        }

    if final_res.status != "repaired":
        return {
            "status": final_res.status,
            "expanded_states": total_expanded,
            "inserted_actions": 0,
            "final_ride_arrival": None,
            "plan": plan_bytes.decode("utf-8"),
        }

    final_plan = parse(final_res.data)
    inserted_total = _count_inserted_actions(initial_plan, normalized_spans, final_res.after)
    final_ride_arrival = max(
        (r.after.time for r in final_res.after.records if r.action.kind == "ride"),
        default=world.initial.time,
    )
    return {
        "status": "repaired",
        "expanded_states": total_expanded,
        "inserted_actions": inserted_total,
        "final_ride_arrival": final_ride_arrival,
        "plan": final_plan.raw.decode("utf-8"),
    }


def execute_corridors(
    prepared_corridors: tuple[CorridorCase, ...],
    *,
    budget: int = 5000,
    limit: int = 60,
    seed: int = 42,
    include_baseline: bool = True,
) -> dict[str, Any]:
    """Execute joint multi-span repatching on pre-validated CorridorCase tuples."""
    budget = require_int(budget, "budget", min_value=0)
    limit = require_int(limit, "limit", min_value=1)
    seed = require_int(seed, "seed", min_value=0)
    if not isinstance(include_baseline, bool):
        raise ValueError(f"include_baseline must be a bool, got {type(include_baseline).__name__}")
    seq = materialize_sequence(prepared_corridors, "prepared_corridors", allow_empty=False)
    seen_ids: set[str] = set()
    for idx, item in enumerate(seq):
        if not isinstance(item, CorridorCase):
            raise ValueError(
                f"prepared_corridors[{idx}] must be a CorridorCase, got {type(item).__name__}"
            )
        if item.corridor_id in seen_ids:
            raise ValueError(
                f"prepared_corridors contains duplicate corridor_id {item.corridor_id!r}"
            )
        seen_ids.add(item.corridor_id)
    prepared_corridors = seq
    reports: list[dict[str, Any]] = []
    joint_repaired = 0
    greedy_repaired = 0
    markers_ok_count = 0
    protected_ok_count = 0
    crlf_ok_count = 0
    crlf_checked_count = 0
    total_expanded = 0
    greedy_total_expanded = 0
    joint_strictly_better_count = 0

    for case in prepared_corridors:
        original_plan = parse(case.plan_bytes)
        normalized_spans = original_plan.select(case.selected_spans)
        res = repair(
            case.plan_bytes,
            case.world,
            list(case.selected_spans),
            budget=budget,
            limit=limit,
        )
        total_expanded += res.expanded
        if res.status == "repaired":
            joint_repaired += 1

        protected_ok, mismatches = verify_protected_bytes_preserved(original_plan, res.data)
        if protected_ok:
            protected_ok_count += 1

        markers_preserved = all(
            case.plan_bytes.count(m) > 0 and res.data.count(m) == case.plan_bytes.count(m)
            for m in case.preserved_markers
        )
        if markers_preserved:
            markers_ok_count += 1

        crlf_preserved: bool | None = None
        if case.preserve_crlf:
            crlf_checked_count += 1
            crlf_preserved = b"\n" not in res.data.replace(b"\r\n", b"")
            if crlf_preserved:
                crlf_ok_count += 1

        joint_inserted = (
            _count_inserted_actions(original_plan, normalized_spans, res.after)
            if res.status == "repaired"
            else 0
        )
        joint_ride_arrival = (
            max((r.after.time for r in res.after.records if r.action.kind == "ride"), default=case.world.initial.time)
            if res.status == "repaired"
            else None
        )

        entry: dict[str, Any] = {
            "corridor_id": case.corridor_id,
            "description": case.description,
            "requested_spans": list(case.selected_spans),
            "normalized_spans": list(res.selected),
            "status": res.status,
            "expanded_states": res.expanded,
            "changed_tokens": res.changed_tokens,
            "inserted_actions": joint_inserted,
            "final_ride_arrival": joint_ride_arrival,
            "intervening_markers_preserved": markers_preserved,
            "protected_bytes_preserved": protected_ok,
            "protected_mismatches": list(mismatches),
            "crlf_preserved": crlf_preserved,
            "repaired_actions": [f"{r.action.kind}:{r.action.arg}" for r in res.after.records],
            "repaired_plan": res.data.decode("utf-8"),
        }

        if include_baseline:
            base = greedy_per_span_baseline(
                case.plan_bytes,
                case.world,
                case.selected_spans,
                budget=budget,
                limit=limit,
            )
            greedy_total_expanded += base["expanded_states"]
            if base["status"] == "repaired":
                greedy_repaired += 1
            strictly_better = (
                res.status == "repaired"
                and (
                    base["status"] != "repaired"
                    or joint_inserted < base["inserted_actions"]
                    or (
                        joint_inserted == base["inserted_actions"]
                        and joint_ride_arrival is not None
                        and base["final_ride_arrival"] is not None
                        and joint_ride_arrival < base["final_ride_arrival"]
                    )
                )
            )
            if strictly_better:
                joint_strictly_better_count += 1
            entry["baseline"] = {
                "status": base["status"],
                "expanded_states": base["expanded_states"],
                "inserted_actions": base["inserted_actions"],
                "final_ride_arrival": base["final_ride_arrival"],
                "joint_strictly_better": strictly_better,
            }

        reports.append(entry)

    n = len(prepared_corridors)
    metrics: dict[str, Any] = {
        "corridors_total": n,
        "joint_success_count": joint_repaired,
        "joint_success_rate": round(joint_repaired / n, 4),
        "intervening_bytes_preserved_rate": round(markers_ok_count / n, 4),
        "protected_bytes_preserved_rate": round(protected_ok_count / n, 4),
        "crlf_preserved_rate": round(crlf_ok_count / crlf_checked_count, 4) if crlf_checked_count else 1.0,
        "total_expanded_states": total_expanded,
    }
    if include_baseline:
        metrics.update(
            {
                "greedy_success_count": greedy_repaired,
                "greedy_success_rate": round(greedy_repaired / n, 4),
                "joint_advantage_rate": round((joint_repaired - greedy_repaired) / n, 4),
                "joint_strictly_better_count": joint_strictly_better_count,
                "greedy_total_expanded_states": greedy_total_expanded,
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
            "corridors": reports,
        },
    }
    return defensive_copy(payload)


def run_corridor_repatching(
    corridors: Any = None,
    *,
    budget: int = 5000,
    limit: int = 60,
    seed: int = 42,
    include_baseline: bool = True,
) -> dict[str, Any]:
    """Run joint multi-span repatching across cold-chain corridors and compare with greedy per-span repair."""
    budget = require_int(budget, "budget", min_value=0)
    limit = require_int(limit, "limit", min_value=1)
    seed = require_int(seed, "seed", min_value=0)
    if not isinstance(include_baseline, bool):
        raise ValueError(f"include_baseline must be a bool, got {type(include_baseline).__name__}")
    prepared = prepare_corridors(corridors, seed=seed)
    return execute_corridors(
        prepared,
        budget=budget,
        limit=limit,
        seed=seed,
        include_baseline=include_baseline,
    )
