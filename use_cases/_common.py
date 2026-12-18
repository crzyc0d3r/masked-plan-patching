"""Shared strict validation, defensive copying, and byte-audit helpers."""
from __future__ import annotations

import copy
from itertools import zip_longest
import math
import re
from collections.abc import Iterable, Mapping
from typing import Any

from planpatch.segments import NAME, Plan, parse
from planpatch.simulator import Event, Ride, State, World

_NAME_STR_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$", re.ASCII)


def require_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Validate an integer parameter, explicitly rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}")
    return value


def require_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    """Validate a finite numeric parameter, rejecting booleans, NaN, and Inf."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None and fval < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {fval}")
    if max_value is not None and fval > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {fval}")
    return fval


def require_non_empty_str(value: Any, name: str) -> str:
    """Validate a non-empty, non-whitespace string."""
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must not be empty or whitespace-only")
    return value


def require_identifier(value: Any, name: str) -> str:
    """Validate a planpatch-compatible ASCII identifier."""
    text = require_non_empty_str(value, name)
    if not _NAME_STR_RE.fullmatch(text) or not re.fullmatch(NAME, text.encode("ascii")):
        raise ValueError(f"{name} must be a valid identifier matching [A-Za-z][A-Za-z0-9_-]*, got {text!r}")
    return text


def require_plan_bytes(value: Any, name: str = "plan_bytes") -> bytes:
    """Validate non-empty UTF-8 plan bytes."""
    if not isinstance(value, (bytes, bytearray)):
        raise ValueError(f"{name} must be bytes, got {type(value).__name__}")
    raw = bytes(value)
    if not raw.strip():
        raise ValueError(f"{name} must not be empty")
    try:
        raw.decode("utf-8", "strict")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{name} must be valid UTF-8: {exc}") from exc
    return raw


def materialize_sequence(
    items: Any,
    name: str,
    *,
    allow_empty: bool = False,
) -> tuple[Any, ...]:
    """Convert an iterable (including generators) into a tuple once, rejecting strings/mappings."""
    if items is None or isinstance(items, (str, bytes, bytearray, Mapping)):
        raise ValueError(f"{name} must be a sequence or iterable of entries, got {type(items).__name__}")
    if not isinstance(items, Iterable):
        raise ValueError(f"{name} must be iterable, got {type(items).__name__}")
    seq = tuple(items)
    if not allow_empty and not seq:
        raise ValueError(f"{name} must not be empty")
    return seq


def require_unique_strings(
    items: Any,
    name: str,
    *,
    allow_empty: bool = False,
    identifier: bool = False,
) -> tuple[str, ...]:
    """Validate an iterable of unique strings (safely rejecting unhashable items)."""
    seq = materialize_sequence(items, name, allow_empty=allow_empty)
    seen: set[str] = set()
    out: list[str] = []
    for idx, item in enumerate(seq):
        val = (
            require_identifier(item, f"{name}[{idx}]")
            if identifier
            else require_non_empty_str(item, f"{name}[{idx}]")
        )
        if val in seen:
            raise ValueError(f"{name} contains duplicate entry {val!r}")
        seen.add(val)
        out.append(val)
    return tuple(out)


def _validate_state(state: Any, name: str) -> State:
    if not isinstance(state, State):
        raise ValueError(f"{name} must be a State, got {type(state).__name__}")
    require_non_empty_str(state.station, f"{name}.station")
    require_int(state.time, f"{name}.time", min_value=0, max_value=1439)
    if not isinstance(state.attended, frozenset):
        raise ValueError(f"{name}.attended must be a frozenset of event IDs, got {type(state.attended).__name__}")
    for idx, ev_id in enumerate(sorted(state.attended, key=repr)):
        require_identifier(ev_id, f"{name}.attended[{idx}]")
    return state


def _validate_ride(ride: Any, name: str) -> Ride:
    if not isinstance(ride, Ride):
        raise ValueError(f"{name} must be a Ride, got {type(ride).__name__}")
    require_identifier(ride.name, f"{name}.name")
    require_non_empty_str(ride.origin, f"{name}.origin")
    require_non_empty_str(ride.destination, f"{name}.destination")
    dep = require_int(ride.depart, f"{name}.depart", min_value=0, max_value=1438)
    arr = require_int(ride.arrive, f"{name}.arrive", min_value=1, max_value=1439)
    if dep >= arr:
        raise ValueError(f"{name} requires depart < arrive, got {dep} >= {arr}")
    return ride


def _validate_event(event: Any, name: str) -> Event:
    if not isinstance(event, Event):
        raise ValueError(f"{name} must be an Event, got {type(event).__name__}")
    require_identifier(event.name, f"{name}.name")
    require_non_empty_str(event.station, f"{name}.station")
    opens = require_int(event.opens, f"{name}.opens", min_value=0, max_value=1439)
    closes = require_int(event.closes, f"{name}.closes", min_value=0, max_value=1439)
    if opens > closes:
        raise ValueError(f"{name} requires opens <= closes, got {opens} > {closes}")
    return event


def parse_world_from_mapping(spec: Mapping[str, Any], name: str = "world") -> World:
    """Construct and validate a planpatch World from a plain dict specification."""
    if not isinstance(spec, Mapping):
        raise ValueError(f"{name} must be a World or mapping, got {type(spec).__name__}")
    init_spec = spec.get("initial")
    if isinstance(init_spec, State):
        initial = _validate_state(init_spec, f"{name}.initial")
    else:
        if not isinstance(init_spec, Mapping):
            raise ValueError(f"{name}.initial must be a State or mapping")
        init_station = require_non_empty_str(init_spec.get("station"), f"{name}.initial.station")
        init_time = require_int(init_spec.get("time"), f"{name}.initial.time", min_value=0, max_value=1439)
        raw_attended = init_spec.get("attended", ())
        attended = frozenset(
            require_unique_strings(raw_attended, f"{name}.initial.attended", allow_empty=True, identifier=True)
        )
        initial = State(init_station, init_time, attended)

    raw_rides = materialize_sequence(spec.get("rides", ()), f"{name}.rides", allow_empty=True)
    rides: list[Ride] = []
    for idx, entry in enumerate(raw_rides):
        if isinstance(entry, Ride):
            rides.append(_validate_ride(entry, f"{name}.rides[{idx}]"))
            continue
        if not isinstance(entry, Mapping):
            raise ValueError(f"{name}.rides[{idx}] must be a Ride or mapping")
        r_name = require_identifier(entry.get("name"), f"{name}.rides[{idx}].name")
        origin = require_non_empty_str(entry.get("origin"), f"{name}.rides[{idx}].origin")
        dest = require_non_empty_str(entry.get("destination"), f"{name}.rides[{idx}].destination")
        depart = require_int(entry.get("depart"), f"{name}.rides[{idx}].depart", min_value=0, max_value=1438)
        arrive = require_int(entry.get("arrive"), f"{name}.rides[{idx}].arrive", min_value=1, max_value=1439)
        rides.append(_validate_ride(Ride(r_name, origin, dest, depart, arrive), f"{name}.rides[{idx}]"))

    raw_events = materialize_sequence(spec.get("events", ()), f"{name}.events", allow_empty=True)
    events: list[Event] = []
    for idx, entry in enumerate(raw_events):
        if isinstance(entry, Event):
            events.append(_validate_event(entry, f"{name}.events[{idx}]"))
            continue
        if not isinstance(entry, Mapping):
            raise ValueError(f"{name}.events[{idx}] must be an Event or mapping")
        e_name = require_identifier(entry.get("name"), f"{name}.events[{idx}].name")
        station = require_non_empty_str(entry.get("station"), f"{name}.events[{idx}].station")
        opens = require_int(entry.get("opens"), f"{name}.events[{idx}].opens", min_value=0, max_value=1439)
        closes = require_int(entry.get("closes"), f"{name}.events[{idx}].closes", min_value=0, max_value=1439)
        events.append(_validate_event(Event(e_name, station, opens, closes), f"{name}.events[{idx}]"))

    return World(initial, tuple(rides), tuple(events))


def coerce_world(value: Any, name: str = "world") -> World:
    """Validate a World instance or build one from a mapping."""
    if isinstance(value, World):
        _validate_state(value.initial, f"{name}.initial")
        for idx, ride in enumerate(value.rides):
            _validate_ride(ride, f"{name}.rides[{idx}]")
        for idx, event in enumerate(value.events):
            _validate_event(event, f"{name}.events[{idx}]")
        return value
    return parse_world_from_mapping(value, name=name)


def world_to_dict(world: World) -> dict[str, Any]:
    """Serialize an immutable World into a fresh JSON-friendly dict."""
    return {
        "initial": {
            "station": world.initial.station,
            "time": world.initial.time,
            "attended": sorted(world.initial.attended),
        },
        "rides": [
            {
                "name": r.name,
                "origin": r.origin,
                "destination": r.destination,
                "depart": r.depart,
                "arrive": r.arrive,
            }
            for r in world.rides
        ],
        "events": [
            {
                "name": e.name,
                "station": e.station,
                "opens": e.opens,
                "closes": e.closes,
            }
            for e in world.events
        ],
    }


def snapshot_protected_nodes(plan: Plan) -> dict[str, tuple[str | None, str, bytes]]:
    """Return {node_name: (parent, kind, raw_bytes)} for every fixed/protected leaf or block."""
    out: dict[str, tuple[str | None, str, bytes]] = {}
    for name in sorted(plan.nodes):
        node = plan.nodes[name]
        if node.fixed:
            out[name] = (node.parent, node.kind, node.span.read(plan.raw))
    return out


def verify_protected_bytes_preserved(original: Plan, candidate_raw: bytes) -> tuple[bool, list[str]]:
    """Verify every fixed node from original survives byte-for-byte with identical parent and kind."""
    try:
        candidate = parse(candidate_raw)
    except ValueError as exc:
        return False, [f"reparse_failed:{exc}"]
    mismatches: list[str] = []
    expected = snapshot_protected_nodes(original)
    for name, (parent, kind, raw_slice) in expected.items():
        saved = candidate.nodes.get(name)
        if saved is None:
            mismatches.append(f"missing:{name}")
            continue
        if saved.parent != parent or saved.kind != kind:
            mismatches.append(f"structure_changed:{name}")
            continue
        if saved.span.read(candidate_raw) != raw_slice:
            mismatches.append(f"bytes_changed:{name}")
    return len(mismatches) == 0, mismatches


def byte_diff_count(before: bytes, after: bytes) -> int:
    """Count positional byte differences plus unequal tails."""
    return sum(a != b for a, b in zip_longest(before, after))


def defensive_copy(value: Any) -> Any:
    """Return an isolated deep copy of nested dict/list/primitive structures."""
    return copy.deepcopy(value)
