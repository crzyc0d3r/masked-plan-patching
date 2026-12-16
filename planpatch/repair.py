"""Find replacements for disjoint regions and accept only a successful full replay."""
from dataclasses import dataclass, replace
from heapq import heappush, heappop
from itertools import count, zip_longest
import json

from .detect import diagnose
from .segments import Action, Span, assemble, encode, parse
from .simulator import State, Trace, clock, execute, observation, replay, transition


@dataclass(frozen=True)
class Result:
    status: str
    data: bytes
    selected: tuple[str, ...]
    before: Trace
    after: Trace
    expanded: int
    changed_tokens: int
    completed_preserved: float

    @property
    def first_failure(self):
        return next((r.step for r in self.before.records if r.failure), None)

    def summary(self):
        return dict(status=self.status, selected=self.selected, first_failure=self.first_failure,
                    changed_tokens=self.changed_tokens, completed_preserved=self.completed_preserved,
                    expanded_states=self.expanded, plan=self.data.decode("utf-8"))


def verify(original, world, spans, proposals, limit):
    """Return the reparsed plan and replay, or reject the entire proposed change."""
    data = assemble(original, spans, proposals)
    candidate = parse(data)
    if candidate.targets != original.targets or candidate.root.name != original.root.name:
        raise ValueError("goal changed")
    for node in original.nodes.values():
        if any(s.start <= node.span.start and node.span.end <= s.end for s in spans):
            continue
        saved = candidate.nodes.get(node.name)
        if saved is None or saved.parent != node.parent or saved.kind != node.kind:
            raise ValueError("unstable identifier or nesting")
        if not any(node.span.start <= s.start < node.span.end for s in spans):
            if saved.span.read(data) != node.span.read(original.raw):
                raise ValueError("preserved bytes changed")
    trace = replay(candidate, world, limit)
    if trace.status != "goal":
        raise ValueError("proposal failed on replay")
    return candidate, trace


def schedule(plan, gaps):
    """A gap stands for a whole editable subtree or one editable step."""
    edits = {s.key: s for s in gaps}

    def visit(node):
        if node.name in edits:
            yield edits[node.name]
        elif node.action:
            yield node
        else:
            for child in node.children:
                yield from visit(child)

    return list(visit(plan.root))


def alternatives(world, state):
    moves = []
    waits = set()
    for ride in world.rides:
        if ride.origin == state.station and ride.depart >= state.time:
            moves.append((ride.depart, ride.arrive, ride.name, Action("ride", ride.name)))
            waits.add(ride.depart)
    waits.update(e.opens for e in world.events if e.station == state.station)
    for t in waits:
        if t > state.time:
            moves.append((t, t, "", Action("wait", t)))
    for _, _, _, action in sorted(moves):
        yield action


def newline(data):
    return b"\r\n" if data.endswith(b"\r\n") else b"\n"


def render(plan, span, actions):
    if not actions:
        return b""
    node = plan.nodes[span.key]
    block = node.kind == "subgoal"
    indent = node.fields["indent"].read(plan.raw)
    nl = newline(span.read(plan.raw))
    prefix = indent + b"subgoal " + node.name.encode() + b" {" + nl if block else b""
    suffix = indent + b"}" + nl if block else b""
    pad = indent + (b"  " if block else b"")
    lines = []
    for i, (action, obs) in enumerate(actions, 1):
        name = node.name
        if block or i > 1:
            name += "-" + str(i)
            while name in plan.nodes:
                name += "-x"
        arg = clock(action.arg) if action.kind == "wait" else action.arg
        line = f"step {name} {action.kind} {arg} expect {json.dumps(obs, ensure_ascii=False)}"
        lines.append(pad + line.encode("utf-8") + nl)
    return prefix + b"".join(lines) + suffix


@dataclass(frozen=True)
class Path:
    state: State
    arrival: int
    position: int = 0
    inserted: int = 0
    executed: int = 0
    routes: tuple = ()
    completed: tuple = ()
    actions: tuple = ()
    used: int = 0


def search(plan, world, spans, budget, limit):
    program = schedule(plan, spans)
    frontier, best, serial = [], {}, count()
    expanded = 0

    def push(p):
        # Positive travel times give a lower bound on the final arrival. Different
        # segment capacities and route-prefix lengths must remain distinct.
        rank = (p.inserted, p.arrival, p.routes)
        key = (p.position, p.state, p.arrival, p.executed, p.used,
               len(p.actions), len(p.routes), tuple(bool(b) for _, b in p.completed))
        if key not in best or rank < best[key]:
            best[key] = rank
            heappush(frontier, (rank, next(serial), key, p))

    push(Path(world.initial, world.initial.time))
    while frontier:
        rank, _, key, path = heappop(frontier)
        if best[key] != rank:
            continue
        if expanded >= budget:
            return "budget_exhausted", expanded, None
        expanded += 1
        if path.position == len(program):
            if not plan.targets <= path.state.attended:
                continue
            # Drop invalidated hints without claiming to infer free-form prose.
            buffers = dict(path.completed)
            buffers.update((s.key, b'""') for s in spans if s.key.endswith(".intent"))
            try:
                encoded = {s.key: encode(s, buffers[s.key]) for s in spans}
                candidate, trace = verify(plan, world, spans, encoded, limit)
            except ValueError:
                continue
            changed = sum(a != b for s in spans for a, b in
                          zip_longest(s.read(plan.raw), buffers[s.key]))
            return "repaired", expanded, (candidate, trace, changed)

        part = program[path.position]
        if not isinstance(part, Span):
            if plan.targets <= path.state.attended:
                push(replace(path, position=path.position + 1))
                continue
            if path.executed >= limit:
                continue
            record = execute(world, path.state, part)
            if not record.failure:
                arrival = record.after.time if part.action.kind == "ride" else path.arrival
                push(replace(path, state=record.after, arrival=arrival,
                             position=path.position + 1, executed=path.executed + 1))
            continue

        # Closing the current region costs no action. Later preserved steps can
        # reject the choice, so retain all feasible alternatives in the frontier.
        payload = render(plan, part, path.actions)
        push(replace(path, position=path.position + 1, used=0, actions=(),
                     completed=path.completed + ((part.key, payload),)))
        if path.executed >= limit or plan.targets <= path.state.attended:
            continue
        for action in alternatives(world, path.state):
            after, failure = transition(world, path.state, action)
            if failure:
                continue
            actions = path.actions + ((action, observation(after, action)),)
            used = len(render(plan, part, actions))
            if used >= part.capacity:
                continue
            ride = action.kind == "ride"
            push(replace(path, state=after, arrival=after.time if ride else path.arrival,
                         inserted=path.inserted + 1, executed=path.executed + 1,
                         routes=path.routes + ((action.arg,) if ride else ()),
                         actions=actions, used=used))
    return "infeasible", expanded, None


def repair(raw, world, selected=None, *, budget=5000, limit=60):
    if budget < 0 or limit < 1:
        raise ValueError("expected a nonnegative state budget and positive leaf limit")
    plan = parse(raw)
    before = replay(plan, world, limit)
    keys = diagnose(plan, world, before) if selected is None else selected
    spans = plan.select(keys)
    ids = tuple(s.key for s in spans)
    if before.status == "goal" or not spans:
        status = "already_valid" if before.status == "goal" else "abstained"
        return Result(status, raw, ids, before, before, 0, 0, 1.0)
    status, expanded, answer = search(plan, world, spans, budget, limit)
    if answer is None:
        return Result(status, raw, ids, before, before, expanded, 0, 1.0)
    candidate, after, changed = answer
    completed = {s.step for s in before.records if not s.failure}
    retained = {s.step for s in after.records if not s.failure} & completed
    same = sum(plan.nodes[k].span.read(raw) == candidate.nodes[k].span.read(candidate.raw)
               for k in retained)
    return Result(status, candidate.raw, ids, before, after, expanded, changed,
                  same / len(completed) if completed else 1.0)
