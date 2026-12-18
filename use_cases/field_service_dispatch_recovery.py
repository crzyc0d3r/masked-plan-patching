"""Field-service dispatch recovery using causal attribution and masked plan patching."""
from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
import json
import random
from collections.abc import Mapping
from typing import Any

from planpatch.detect import diagnose
from planpatch.repair import alternatives, repair
from planpatch.segments import Action, parse
from planpatch.simulator import Event, Ride, State, World, clock, observation, replay, transition

from ._common import (
    byte_diff_count,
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

SLUG = "field_service_dispatch_recovery"
TITLE = "Field-Service Dispatch Recovery with SLA Preservation"
SUMMARY = (
    "Traces missed field-service SLA failures back to delayed or misrouted dispatch legs, "
    "patches only the causal span and invalidated route hint, and preserves completed visits "
    "and fixed commitments byte-for-byte."
)


@dataclass(frozen=True)
class DispatchIncident:
    """Immutable incident definition pairing an itinerary plan with a disrupted timetable."""

    incident_id: str
    description: str
    plan_bytes: bytes
    world: World
    metadata: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        inc_id = require_identifier(self.incident_id, "incident_id")
        desc = require_non_empty_str(self.description, "description")
        raw = require_plan_bytes(self.plan_bytes, "plan_bytes")
        world = coerce_world(self.world, "world")
        parse(raw)
        meta_pairs = _validate_metadata_pairs(self.metadata, "metadata")
        object.__setattr__(self, "incident_id", inc_id)
        object.__setattr__(self, "description", desc)
        object.__setattr__(self, "plan_bytes", raw)
        object.__setattr__(self, "world", world)
        object.__setattr__(self, "metadata", meta_pairs)


def _make_decoy_rides(rng: random.Random, prefix: str) -> list[Ride]:
    """Generate deterministic non-optimal regional feeder rides so search evaluates a fuller graph."""
    pairs = [
        ("Depot", "WestSubstation", 460),
        ("WestSubstation", "CentralHub", 565),
        ("NorthClinic", "WestSubstation", 550),
        ("CentralHub", "SouthLab", 585),
        ("EastPlant", "WestSubstation", 580),
        ("NorthClinic", "EastPlant", 590),
    ]
    decoys: list[Ride] = []
    for idx, (orig, dest, base_dep) in enumerate(pairs):
        jitter = rng.randint(0, 12)
        dep = base_dep + jitter
        dur = 35 + rng.randint(5, 25)
        arr = min(1435, dep + dur)
        decoys.append(Ride(f"{prefix}_feeder_{idx}", orig, dest, dep, arr))
    return decoys


def build_default_incidents(seed: int = 42) -> list[dict[str, Any]]:
    """Return fresh, isolated default field-service incident dictionaries for a given seed."""
    seed = require_int(seed, "seed", min_value=0)
    rng = random.Random(seed)

    # 1. Delayed express leg causes downstream SLA window breach; prior morning visit & afternoon wrap survive.
    plan_delayed = (
        b'goal field_day north_pm,east_repair,south_calib {\n'
        b'  subgoal morning_check intent "scheduled preventive check" {\n'
        b'    step shuttle_m1 ride depot_north expect "NorthClinic@07:55" intent "first morning shuttle"\n'
        b'    fixed step visit_north attend north_pm expect "north_pm:NorthClinic@08:00"\n'
        b'  }\n'
        b'  subgoal midday_transfer intent "via direct_east" {\n'
        b'    step east_leg ride direct_east expect "EastPlant@09:35" intent "direct regional express to EastPlant"\n'
        b'  }\n'
        b'  subgoal afternoon_wrap intent "fixed regional SLA handoffs" {\n'
        b'    fixed step east_sla attend east_repair expect "east_repair:EastPlant@09:00"\n'
        b'    fixed step hub_return ride east_to_south expect "SouthLab@09:50"\n'
        b'    fixed step south_audit attend south_calib expect "south_calib:SouthLab@10:00"\n'
        b'  }\n'
        b'}\n'
    )
    rides_delayed = [
        Ride("depot_north", "Depot", "NorthClinic", 455, 475),
        Ride("direct_east", "NorthClinic", "EastPlant", 495, 575),
        Ride("north_to_hub", "NorthClinic", "CentralHub", 495, 515),
        Ride("hub_to_east", "CentralHub", "EastPlant", 520, 535),
        Ride("slow_hub_east", "CentralHub", "EastPlant", 525, 565),
        Ride("east_to_south", "EastPlant", "SouthLab", 560, 590),
    ] + _make_decoy_rides(rng, "d1")
    rng.shuffle(rides_delayed)
    world_delayed = World(
        State("Depot", 450),
        tuple(rides_delayed),
        (
            Event("north_pm", "NorthClinic", 480, 495),
            Event("east_repair", "EastPlant", 540, 555),
            Event("south_calib", "SouthLab", 600, 620),
        ),
    )

    # 2. Misrouted shuttle sends technician to wrong station, discovered at fixed connecting leg.
    plan_wrong_station = (
        b'goal field_day north_pm,south_calib {\n'
        b'  subgoal morning_check intent "preventive visit at NorthClinic" {\n'
        b'    step shuttle_m1 ride depot_north expect "NorthClinic@07:55" intent "first morning shuttle"\n'
        b'    fixed step visit_north attend north_pm expect "north_pm:NorthClinic@08:00"\n'
        b'  }\n'
        b'  subgoal hub_transfer intent "via west_detour" {\n'
        b'    step transfer_leg ride west_detour expect "WestSubstation@08:35" intent "regional transfer toward hub"\n'
        b'  }\n'
        b'  subgoal afternoon_wrap intent "fixed final dispatch" {\n'
        b'    fixed step final_hop ride hub_to_south expect "SouthLab@09:20"\n'
        b'    fixed step south_audit attend south_calib expect "south_calib:SouthLab@09:30"\n'
        b'  }\n'
        b'}\n'
    )
    rides_wrong = [
        Ride("depot_north", "Depot", "NorthClinic", 455, 475),
        Ride("west_detour", "NorthClinic", "WestSubstation", 495, 515),
        Ride("north_hub_fast", "NorthClinic", "CentralHub", 495, 515),
        Ride("north_hub_late", "NorthClinic", "CentralHub", 500, 530),
        Ride("hub_to_south", "CentralHub", "SouthLab", 535, 560),
    ] + _make_decoy_rides(rng, "d2")
    rng.shuffle(rides_wrong)
    world_wrong = World(
        State("Depot", 450),
        tuple(rides_wrong),
        (
            Event("north_pm", "NorthClinic", 480, 495),
            Event("south_calib", "SouthLab", 570, 585),
        ),
    )

    # 3. Stale inventory hold wait causes missed departure on a fixed express shuttle; repair deletes wait.
    plan_stale_wait = (
        b'goal field_day north_pm,south_calib {\n'
        b'  subgoal morning_check intent "morning maintenance and staging" {\n'
        b'    step shuttle_m1 ride depot_north expect "NorthClinic@07:55" intent "first morning shuttle"\n'
        b'    fixed step visit_north attend north_pm expect "north_pm:NorthClinic@08:00"\n'
        b'    step staging_hold wait 08:50 expect "NorthClinic@08:50" intent "legacy morning inventory staging hold"\n'
        b'  }\n'
        b'  subgoal afternoon_wrap intent "fixed express dispatch" {\n'
        b'    fixed step express_link ride north_express expect "SouthLab@09:05"\n'
        b'    fixed step south_audit attend south_calib expect "south_calib:SouthLab@09:15"\n'
        b'  }\n'
        b'}\n'
    )
    rides_wait = [
        Ride("depot_north", "Depot", "NorthClinic", 455, 475),
        Ride("north_express", "NorthClinic", "SouthLab", 510, 545),
    ] + _make_decoy_rides(rng, "d3")
    rng.shuffle(rides_wait)
    world_wait = World(
        State("Depot", 450),
        tuple(rides_wait),
        (
            Event("north_pm", "NorthClinic", 480, 495),
            Event("south_calib", "SouthLab", 555, 570),
        ),
    )

    # 4. Fixed/immutable escort leg causes SLA miss; planner must abstain and keep original bytes verbatim.
    plan_fixed_culprit = (
        b'goal field_day east_repair {\n'
        b'  subgoal escorted_run intent "security locked transit" {\n'
        b'    fixed step vip_escort ride late_escort expect "EastPlant@09:35" intent "mandatory security escort"\n'
        b'  }\n'
        b'  fixed step east_sla attend east_repair expect "east_repair:EastPlant@09:00"\n'
        b'}\n'
    )
    rides_fixed = [
        Ride("late_escort", "Depot", "EastPlant", 465, 575),
        Ride("fast_unapproved", "Depot", "EastPlant", 465, 525),
    ] + _make_decoy_rides(rng, "d4")
    rng.shuffle(rides_fixed)
    world_fixed = World(
        State("Depot", 450),
        tuple(rides_fixed),
        (Event("east_repair", "EastPlant", 540, 555),),
    )

    return [
        {
            "incident_id": "delayed_express_sla",
            "description": "Delayed direct express breaches downstream EastPlant SLA window.",
            "plan_bytes": plan_delayed,
            "world": world_to_dict(world_delayed),
            "metadata": {"region": "east-grid", "tags": ["missed_window", "via_hint"]},
        },
        {
            "incident_id": "misrouted_shuttle_depot",
            "description": "Wrong-station transfer strands technician before fixed SouthLab connector.",
            "plan_bytes": plan_wrong_station,
            "world": world_to_dict(world_wrong),
            "metadata": {"region": "south-grid", "tags": ["wrong_station", "via_hint"]},
        },
        {
            "incident_id": "stale_buffer_wait",
            "description": "Obsolete staging wait misses fixed NorthClinic-to-SouthLab departure.",
            "plan_bytes": plan_stale_wait,
            "world": world_to_dict(world_wait),
            "metadata": {"region": "north-grid", "tags": ["missed_departure", "wait_deletion"]},
        },
        {
            "incident_id": "fixed_vip_lockout",
            "description": "Immutable fixed escort leg misses SLA window; repair must abstain.",
            "plan_bytes": plan_fixed_culprit,
            "world": world_to_dict(world_fixed),
            "metadata": {"region": "east-grid", "tags": ["immutable_culprit", "abstention"]},
        },
    ]


def _validate_metadata_pairs(raw_meta: Any, label: str) -> tuple[tuple[str, str], ...]:
    pairs = materialize_sequence(raw_meta, label, allow_empty=True)
    out: list[tuple[str, str]] = []
    seen_keys: set[str] = set()
    for j, entry in enumerate(pairs):
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise ValueError(f"{label}[{j}] must be a (key, json_value) 2-tuple")
        k = require_non_empty_str(entry[0], f"{label}[{j}][0]")
        if k in seen_keys:
            raise ValueError(f"{label} contains duplicate key {k!r}")
        seen_keys.add(k)
        v = require_non_empty_str(entry[1], f"{label}[{j}][1]")
        try:
            parsed_val = json.loads(v)
            normalized = json.dumps(parsed_val, sort_keys=True, ensure_ascii=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label}[{j}][1] must be finite JSON text: {exc}") from exc
        out.append((k, normalized))
    return tuple(sorted(out, key=lambda kv: kv[0]))


def _normalize_incident(raw_item: Any, index: int) -> DispatchIncident:
    """Validate and snapshot a single incident from a DispatchIncident or mapping."""
    if isinstance(raw_item, DispatchIncident):
        inc_id = require_identifier(raw_item.incident_id, f"incidents[{index}].incident_id")
        desc = require_non_empty_str(raw_item.description, f"incidents[{index}].description")
        plan_bytes = require_plan_bytes(raw_item.plan_bytes, f"incidents[{index}].plan_bytes")
        world = coerce_world(raw_item.world, f"incidents[{index}].world")
        parse(plan_bytes)
        meta_pairs = _validate_metadata_pairs(raw_item.metadata, f"incidents[{index}].metadata")
        return DispatchIncident(inc_id, desc, plan_bytes, world, meta_pairs)

    if not isinstance(raw_item, Mapping):
        raise ValueError(f"incidents[{index}] must be a DispatchIncident or mapping")

    inc_id = require_identifier(raw_item.get("incident_id"), f"incidents[{index}].incident_id")
    desc = require_non_empty_str(raw_item.get("description"), f"incidents[{index}].description")
    plan_val = raw_item.get("plan_bytes")
    if plan_val is None and "plan_text" in raw_item:
        plan_text = require_non_empty_str(raw_item.get("plan_text"), f"incidents[{index}].plan_text")
        plan_bytes = plan_text.encode("utf-8")
    else:
        plan_bytes = require_plan_bytes(plan_val, f"incidents[{index}].plan_bytes")
    world = coerce_world(raw_item.get("world"), f"incidents[{index}].world")
    parse(plan_bytes)

    meta_pairs_list: list[tuple[str, str]] = []
    meta = raw_item.get("metadata")
    if meta is not None:
        if not isinstance(meta, Mapping):
            raise ValueError(f"incidents[{index}].metadata must be a mapping")
        for k in sorted(meta, key=repr):
            key_s = require_non_empty_str(k, f"incidents[{index}].metadata key")
            try:
                val_s = json.dumps(
                    defensive_copy(meta[k]),
                    sort_keys=True,
                    ensure_ascii=True,
                    allow_nan=False,
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"incidents[{index}].metadata[{key_s!r}] must be finite JSON-serializable: {exc}"
                ) from exc
            meta_pairs_list.append((key_s, val_s))

    return DispatchIncident(inc_id, desc, plan_bytes, world, tuple(meta_pairs_list))


def prepare_dispatch_incidents(
    incidents: Any = None,
    *,
    seed: int = 42,
) -> tuple[DispatchIncident, ...]:
    """Validate and freeze dispatch incidents once (useful for symmetric benchmarking)."""
    seed = require_int(seed, "seed", min_value=0)
    raw_list = (
        build_default_incidents(seed=seed)
        if incidents is None
        else materialize_sequence(incidents, "incidents", allow_empty=False)
    )
    parsed: list[DispatchIncident] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw_list):
        inc = _normalize_incident(item, idx)
        if inc.incident_id in seen_ids:
            raise ValueError(f"incidents contains duplicate incident_id {inc.incident_id!r}")
        seen_ids.add(inc.incident_id)
        parsed.append(inc)
    return tuple(parsed)


def full_plan_replan_baseline(
    plan_bytes: bytes,
    world: World,
    *,
    budget: int = 5000,
    limit: int = 60,
) -> dict[str, Any]:
    """Fair full-plan regeneration baseline using the same simulator transitions and preference rank."""
    plan_bytes = require_plan_bytes(plan_bytes, "plan_bytes")
    world = coerce_world(world, "world")
    budget = require_int(budget, "budget", min_value=0)
    limit = require_int(limit, "limit", min_value=1)

    original = parse(plan_bytes)
    before = replay(original, world, limit)
    if before.status == "goal":
        return {
            "status": "already_valid",
            "expanded_states": 0,
            "changed_tokens": 0,
            "completed_preserved": 1.0,
            "protected_bytes_preserved": True,
            "repaired_steps": [r.step for r in before.records],
            "plan": plan_bytes.decode("utf-8"),
        }
    if not diagnose(original, world, before):
        return {
            "status": "abstained",
            "expanded_states": 0,
            "changed_tokens": 0,
            "completed_preserved": 1.0,
            "protected_bytes_preserved": True,
            "repaired_steps": [r.step for r in before.records],
            "plan": plan_bytes.decode("utf-8"),
        }

    # Bounded best-first search from world.initial to satisfy original.targets without preserving spans.
    frontier: list[tuple[tuple[int, int, tuple[str, ...]], int, tuple[Any, ...], State, int, tuple[tuple[Action, str], ...]]] = []
    best: dict[tuple[Any, ...], tuple[int, int, tuple[str, ...]]] = {}
    serial = count()
    expanded = 0

    def push(
        state: State,
        arrival: int,
        steps: tuple[tuple[Action, str], ...],
        routes: tuple[str, ...],
    ) -> None:
        rank = (len(steps), arrival, routes)
        key = (state, arrival, len(routes))
        if key not in best or rank < best[key]:
            best[key] = rank
            heappush(frontier, (rank, next(serial), key, state, arrival, steps))

    push(world.initial, world.initial.time, (), ())
    chosen_steps: tuple[tuple[Action, str], ...] | None = None
    status = "infeasible"

    while frontier:
        rank, _, key, state, arrival, steps = heappop(frontier)
        if best[key] != rank:
            continue
        if expanded >= budget:
            status = "budget_exhausted"
            break
        expanded += 1
        if original.targets <= state.attended:
            chosen_steps = steps
            status = "repaired"
            break
        if len(steps) >= limit:
            continue

        # Candidate actions: attend any unvisited target event at current station, plus rides/waits.
        candidate_actions: list[Action] = []
        for target in sorted(original.targets):
            ev = world.calendar.get(target)
            if ev is not None and ev.station == state.station and target not in state.attended:
                candidate_actions.append(Action("attend", target))
        candidate_actions.extend(alternatives(world, state))

        for action in candidate_actions:
            after, failure = transition(world, state, action)
            if failure:
                continue
            obs = observation(after, action)
            next_arrival = after.time if action.kind == "ride" else arrival
            next_routes = rank[2] + ((str(action.arg),) if action.kind == "ride" else ())
            push(after, next_arrival, steps + ((action, obs),), next_routes)

    if chosen_steps is None:
        return {
            "status": status,
            "expanded_states": expanded,
            "changed_tokens": 0,
            "completed_preserved": 1.0,
            "protected_bytes_preserved": True,
            "repaired_steps": [r.step for r in before.records],
            "plan": plan_bytes.decode("utf-8"),
        }

    # Render a flat regenerated plan from scratch, avoiding ID collision with original.root.name.
    targets_csv = ",".join(sorted(original.targets))
    used_ids: set[str] = {original.root.name}
    lines = [f"goal {original.root.name} {targets_csv} {{\n"]
    for idx, (action, obs) in enumerate(chosen_steps, 1):
        step_id = f"regen_{idx}"
        while step_id in used_ids:
            step_id += "_s"
        used_ids.add(step_id)
        arg_text = clock(action.arg) if action.kind == "wait" else str(action.arg)
        prefix = "fixed " if action.kind == "attend" else ""
        lines.append(
            f"  {prefix}step {step_id} {action.kind} {arg_text} "
            f"expect {json.dumps(obs, ensure_ascii=False)}\n"
        )
    lines.append("}\n")
    candidate_raw = "".join(lines).encode("utf-8")
    candidate = parse(candidate_raw)
    after_trace = replay(candidate, world, limit)
    if after_trace.status != "goal":
        return {
            "status": "infeasible",
            "expanded_states": expanded,
            "changed_tokens": 0,
            "completed_preserved": 1.0,
            "protected_bytes_preserved": True,
            "repaired_steps": [r.step for r in before.records],
            "plan": plan_bytes.decode("utf-8"),
        }

    completed = {r.step for r in before.records if not r.failure}
    retained = {r.step for r in after_trace.records if not r.failure} & completed
    same = sum(
        original.nodes[k].span.read(plan_bytes) == candidate.nodes[k].span.read(candidate_raw)
        for k in retained
    )
    completed_preserved = same / len(completed) if completed else 1.0
    protected_ok, _ = verify_protected_bytes_preserved(original, candidate_raw)
    return {
        "status": "repaired",
        "expanded_states": expanded,
        "changed_tokens": byte_diff_count(plan_bytes, candidate_raw),
        "completed_preserved": round(completed_preserved, 4),
        "protected_bytes_preserved": protected_ok,
        "repaired_steps": [r.step for r in after_trace.records],
        "plan": candidate_raw.decode("utf-8"),
    }


def execute_dispatch_incidents(
    prepared_incidents: tuple[DispatchIncident, ...],
    *,
    budget: int = 5000,
    limit: int = 60,
    seed: int = 42,
    include_baseline: bool = True,
) -> dict[str, Any]:
    """Execute field-service dispatch recovery on pre-validated DispatchIncident tuples."""
    budget = require_int(budget, "budget", min_value=0)
    limit = require_int(limit, "limit", min_value=1)
    seed = require_int(seed, "seed", min_value=0)
    if not isinstance(include_baseline, bool):
        raise ValueError(f"include_baseline must be a bool, got {type(include_baseline).__name__}")
    seq = materialize_sequence(prepared_incidents, "prepared_incidents", allow_empty=False)
    seen_ids: set[str] = set()
    for idx, item in enumerate(seq):
        if not isinstance(item, DispatchIncident):
            raise ValueError(
                f"prepared_incidents[{idx}] must be a DispatchIncident, got {type(item).__name__}"
            )
        if item.incident_id in seen_ids:
            raise ValueError(
                f"prepared_incidents contains duplicate incident_id {item.incident_id!r}"
            )
        seen_ids.add(item.incident_id)
    prepared_incidents = seq

    reports: list[dict[str, Any]] = []
    repaired_count = 0
    baseline_repaired_count = 0
    abstained_count = 0
    protected_ok_count = 0
    via_cleared_count = 0
    masked_tokens_on_repaired: list[int] = []
    paired_masked_tokens: list[int] = []
    paired_baseline_tokens: list[int] = []
    baseline_all_tokens_on_repaired: list[int] = []
    masked_completed_preserved: list[float] = []
    baseline_all_completed_preserved: list[float] = []
    baseline_all_protected_ok_on_repaired = 0
    total_expanded = 0
    baseline_total_expanded = 0

    for inc in prepared_incidents:
        original_plan = parse(inc.plan_bytes)
        res = repair(inc.plan_bytes, inc.world, budget=budget, limit=limit)
        protected_ok, mismatches = verify_protected_bytes_preserved(original_plan, res.data)
        if protected_ok:
            protected_ok_count += 1
        total_expanded += res.expanded

        # Verify in the actual reparsed bytes that every selected .intent field was cleared to "".
        cleared_intents: list[str] = []
        if res.status == "repaired":
            repaired_plan = parse(res.data)
            for key in res.selected:
                if key.endswith(".intent"):
                    node_name = key[: -len(".intent")]
                    node_after = repaired_plan.nodes.get(node_name)
                    if node_after is not None and node_after.intent == "":
                        cleared_intents.append(key)
            if cleared_intents:
                via_cleared_count += len(cleared_intents)

        if res.status == "repaired":
            repaired_count += 1
            masked_tokens_on_repaired.append(res.changed_tokens)
            masked_completed_preserved.append(res.completed_preserved)
        elif res.status == "abstained":
            abstained_count += 1

        entry: dict[str, Any] = {
            "incident_id": inc.incident_id,
            "description": inc.description,
            "metadata": {k: json.loads(v) for k, v in inc.metadata},
            "initial_status": res.before.status,
            "first_failure": res.first_failure,
            "status": res.status,
            "selected_spans": list(res.selected),
            "cleared_intents": cleared_intents,
            "changed_tokens": res.changed_tokens,
            "completed_preserved": round(res.completed_preserved, 4),
            "expanded_states": res.expanded,
            "protected_bytes_preserved": protected_ok,
            "protected_mismatches": list(mismatches),
            "rollback_exact": res.data == inc.plan_bytes,
            "final_status": res.after.status,
            "repaired_steps": [r.step for r in res.after.records],
            "repaired_actions": [f"{r.action.kind}:{r.action.arg}" for r in res.after.records],
            "repaired_plan": res.data.decode("utf-8"),
        }

        if include_baseline:
            base = full_plan_replan_baseline(inc.plan_bytes, inc.world, budget=budget, limit=limit)
            baseline_total_expanded += base["expanded_states"]
            if base["status"] == "repaired":
                baseline_repaired_count += 1
                baseline_all_tokens_on_repaired.append(base["changed_tokens"])
                baseline_all_completed_preserved.append(base["completed_preserved"])
                if base["protected_bytes_preserved"]:
                    baseline_all_protected_ok_on_repaired += 1
            if res.status == "repaired" and base["status"] == "repaired":
                paired_masked_tokens.append(res.changed_tokens)
                paired_baseline_tokens.append(base["changed_tokens"])
            entry["baseline"] = {
                "status": base["status"],
                "changed_tokens": base["changed_tokens"],
                "completed_preserved": base["completed_preserved"],
                "protected_bytes_preserved": base["protected_bytes_preserved"],
                "expanded_states": base["expanded_states"],
            }

        reports.append(entry)

    n = len(prepared_incidents)
    mean_masked_tokens: float | None = (
        round(sum(masked_tokens_on_repaired) / len(masked_tokens_on_repaired), 2)
        if masked_tokens_on_repaired
        else None
    )
    paired_mean_masked_tokens = (
        sum(paired_masked_tokens) / len(paired_masked_tokens)
        if paired_masked_tokens
        else 0.0
    )
    mean_baseline_tokens: float | None = (
        round(sum(baseline_all_tokens_on_repaired) / len(baseline_all_tokens_on_repaired), 2)
        if baseline_all_tokens_on_repaired
        else None
    )
    raw_paired_baseline_tokens_mean = (
        sum(paired_baseline_tokens) / len(paired_baseline_tokens)
        if paired_baseline_tokens
        else 0.0
    )
    token_reduction_pct = (
        round(100.0 * (1.0 - paired_mean_masked_tokens / raw_paired_baseline_tokens_mean), 2)
        if raw_paired_baseline_tokens_mean > 0
        else 0.0
    )
    mean_masked_preserved: float | None = (
        round(sum(masked_completed_preserved) / len(masked_completed_preserved), 4)
        if masked_completed_preserved
        else None
    )
    mean_baseline_preserved: float | None = (
        round(sum(baseline_all_completed_preserved) / len(baseline_all_completed_preserved), 4)
        if baseline_all_completed_preserved
        else None
    )

    metrics: dict[str, Any] = {
        "incidents_total": n,
        "repaired_count": repaired_count,
        "abstained_count": abstained_count,
        "via_intents_cleared": via_cleared_count,
        "protected_bytes_preserved_rate": round(protected_ok_count / n, 4),
        "mean_changed_tokens_repaired": mean_masked_tokens,
        "mean_completed_preserved_repaired": mean_masked_preserved,
        "total_expanded_states": total_expanded,
    }
    if include_baseline:
        metrics.update(
            {
                "baseline_repaired_count": baseline_repaired_count,
                "baseline_mean_changed_tokens_repaired": mean_baseline_tokens,
                "token_churn_reduction_pct": token_reduction_pct,
                "baseline_mean_completed_preserved_repaired": mean_baseline_preserved,
                "baseline_protected_bytes_preserved_rate_repaired": (
                    round(
                        baseline_all_protected_ok_on_repaired / len(baseline_all_tokens_on_repaired),
                        4,
                    )
                    if baseline_all_tokens_on_repaired
                    else None
                ),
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
            "incidents": reports,
        },
    }
    return defensive_copy(payload)


def run_dispatch_recovery(
    incidents: Any = None,
    *,
    budget: int = 5000,
    limit: int = 60,
    seed: int = 42,
    include_baseline: bool = True,
) -> dict[str, Any]:
    """Execute field-service dispatch recovery across incidents using planpatch."""
    budget = require_int(budget, "budget", min_value=0)
    limit = require_int(limit, "limit", min_value=1)
    seed = require_int(seed, "seed", min_value=0)
    if not isinstance(include_baseline, bool):
        raise ValueError(f"include_baseline must be a bool, got {type(include_baseline).__name__}")
    prepared = prepare_dispatch_incidents(incidents, seed=seed)
    return execute_dispatch_incidents(
        prepared,
        budget=budget,
        limit=limit,
        seed=seed,
        include_baseline=include_baseline,
    )
