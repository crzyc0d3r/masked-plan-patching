"""A single-day, deterministic itinerary simulator with an immutable world."""
from dataclasses import dataclass, replace
from types import MappingProxyType
import re

from .segments import Action, NAME, Plan


def clock(t):
    return f"{t // 60:02d}:{t % 60:02d}"


@dataclass(frozen=True)
class Ride:
    name: str
    origin: str
    destination: str
    depart: int
    arrive: int


@dataclass(frozen=True)
class Event:
    name: str
    station: str
    opens: int
    closes: int


@dataclass(frozen=True)
class State:
    station: str
    time: int
    attended: frozenset[str] = frozenset()

    def __post_init__(self):
        if not 0 <= self.time < 1440:
            raise ValueError("invalid initial clock")


def index(records):
    data = {}
    for record in records:
        if record.name in data or not re.fullmatch(NAME, record.name.encode()):
            raise ValueError("duplicate or invalid record name")
        data[record.name] = record
    return MappingProxyType(data)


@dataclass(frozen=True)
class World:
    initial: State
    rides: tuple[Ride, ...]
    events: tuple[Event, ...]

    def __post_init__(self):
        for ride in self.rides:
            if not 0 <= ride.depart < ride.arrive < 1440:
                raise ValueError("invalid ride times")
        for event in self.events:
            if not 0 <= event.opens <= event.closes < 1440:
                raise ValueError("invalid appointment window")
        object.__setattr__(self, "rides", tuple(self.rides))
        object.__setattr__(self, "events", tuple(self.events))
        object.__setattr__(self, "routes", index(self.rides))
        object.__setattr__(self, "calendar", index(self.events))


@dataclass(frozen=True)
class Record:
    step: str
    action: Action
    before: State
    after: State
    expected: str | None
    actual: str
    failure: str | None


@dataclass(frozen=True)
class Trace:
    status: str
    state: State
    records: tuple[Record, ...]


def transition(world, state, action):
    """Ride and attend include waiting until departure or opening time."""
    kind, arg = action.kind, action.arg
    if kind == "ride":
        ride = world.routes.get(arg)
        if ride is None:
            return state, "unknown_ride"
        if state.station != ride.origin:
            return state, "wrong_station"
        if state.time > ride.depart:
            return state, "missed_departure"
        return replace(state, station=ride.destination, time=ride.arrive), None
    if kind == "wait":
        if arg < state.time:
            return state, "past_wait"
        if arg == state.time:
            return state, "no_progress"
        return replace(state, time=arg), None
    if kind == "attend":
        event = world.calendar.get(arg)
        if event is None:
            return state, "unknown_event"
        if state.station != event.station:
            return state, "wrong_station"
        if state.time > event.closes:
            return state, "missed_window"
        if arg in state.attended:
            return state, "no_progress"
        return replace(state, time=max(state.time, event.opens),
                       attended=state.attended | {arg}), None
    return state, "invalid_action"


def observation(state, action):
    label = f"{state.station}@{clock(state.time)}"
    if action.kind == "attend":
        return f"{action.arg}:{label}"
    return label


def execute(world, state, node):
    after, error = transition(world, state, node.action)
    actual = observation(after, node.action) if not error else error
    if not error and node.expect is not None and actual != node.expect:
        error = "observation_mismatch"
    return Record(node.name, node.action, state, after, node.expect, actual, error)


def replay(plan: Plan, world: World, limit=60) -> Trace:
    state, records = world.initial, []
    for node in plan.leaves:
        if plan.targets <= state.attended:
            break
        if len(records) >= limit:
            return Trace("leaf_limit", state, tuple(records))
        step = execute(world, state, node)
        records.append(step)
        state = step.after
        if step.failure:
            return Trace(step.failure, state, tuple(records))
    status = "goal" if plan.targets <= state.attended else "incomplete"
    return Trace(status, state, tuple(records))
