"""A line grammar over UTF-8 bytes. All coordinates refer to the original input."""
from dataclasses import dataclass, field
import json
import re

MASK, DELETE = -1, -2
NAME = rb"[A-Za-z][A-Za-z0-9_-]*"
QUOTED = rb'"(?:[^"\\\r\n]|\\.)*"'
HEAD = rb"(?P<indent>[ \t]*)(?P<fixed>fixed[ \t]+)?"
ID = rb"[ \t]+(?P<id>" + NAME + rb")"
INTENT = rb"(?:[ \t]+intent[ \t]+(?P<intent>" + QUOTED + rb"))?"
END = rb"[ \t]*(?:\r?\n)?"
GOAL = re.compile(rb"[ \t]*goal" + ID + rb"[ \t]+(?P<targets>" + NAME +
                  rb"(?:," + NAME + rb")*)[ \t]*\{" + END)
GROUP = re.compile(HEAD + rb"subgoal" + ID + INTENT + rb"[ \t]*\{" + END)
STEP = re.compile(HEAD + rb"step" + ID + rb"[ \t]+(?P<action>ride|wait|attend)"
                  rb"[ \t]+(?P<arg>" + NAME + rb"|[0-9]{2}:[0-9]{2})"
                  rb"(?:[ \t]+expect[ \t]+(?P<expect>" + QUOTED + rb"))?"
                  + INTENT + END)


def minute(text: str) -> int:
    if not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", text, re.ASCII):
        raise ValueError(f"invalid time {text!r}")
    hour, mins = map(int, text.split(":"))
    return 60 * hour + mins


@dataclass(frozen=True, order=True)
class Span:
    start: int
    end: int
    key: str

    @property
    def capacity(self):
        return 2 * (self.end - self.start)

    def read(self, raw):
        return raw[self.start:self.end]


@dataclass(frozen=True)
class Action:
    kind: str
    arg: str | int


@dataclass
class Node:
    name: str
    kind: str
    span: Span
    fields: dict[str, Span]
    fixed: bool
    parent: str | None = None
    action: Action | None = None
    expect: str | None = None
    intent: str | None = None
    children: list["Node"] = field(default_factory=list)

    def protected(self):
        return self.fixed or any(child.protected() for child in self.children)


@dataclass
class Plan:
    raw: bytes
    targets: frozenset[str]
    root: Node
    nodes: dict[str, Node]
    leaves: list[Node]

    def select(self, keys):
        spans = []
        for key in keys:
            name, dot, part = key.partition(".")
            node = self.nodes.get(name)
            if node is None or node.kind == "goal" or node.fixed:
                raise ValueError(f"unknown or immutable selection {key}")
            if dot:
                if part != "intent" or part not in node.fields:
                    raise ValueError(f"unknown or immutable field {key}")
                spans.append(node.fields[part])
            else:
                if node.protected():
                    raise ValueError(f"selection would change a fixed step {key}")
                spans.append(node.span)
        return normalize(spans)


def parse(raw: bytes) -> Plan:
    raw.decode("utf-8", "strict")
    stack, nodes, leaves = [], {}, []
    targets = frozenset()
    offset = 0
    for number, line in enumerate(raw.splitlines(keepends=True), 1):
        start, offset = offset, offset + len(line)
        if re.fullmatch(END, line):
            continue
        if re.fullmatch(rb"[ \t]*\}" + END, line):
            if not stack or not stack[-1].children:
                raise ValueError(f"line {number}: empty or unmatched block")
            group = stack.pop()
            group.span = Span(group.span.start, offset, group.name)
            continue
        if not stack:
            match = GOAL.fullmatch(line) if not nodes else None
            kind = "goal"
        elif match := GROUP.fullmatch(line):
            kind = "subgoal"
        else:
            kind, match = "step", STEP.fullmatch(line)
        if not match:
            raise ValueError(f"line {number}: invalid nesting or action")
        parts = {k: v for k, v in match.groupdict().items() if v is not None}
        name = parts["id"].decode()
        if name in nodes:
            raise ValueError(f"line {number}: repeated id {name}")
        fields = {k: Span(start + match.start(k), start + match.end(k), name + "." + k)
                  for k in parts}
        fixed = "fixed" in parts or bool(stack and stack[-1].fixed)
        node = Node(name, kind, Span(start, offset, name), fields, fixed)
        for key in ("intent", "expect"):
            if key in parts:
                value = json.loads(parts[key].decode())
                value.encode("utf-8", "strict")
                setattr(node, key, value)
        nodes[name] = node
        if stack:
            node.parent = stack[-1].name
            stack[-1].children.append(node)
        if kind == "step":
            op, arg = parts["action"].decode(), parts["arg"].decode()
            if op == "wait":
                arg = minute(arg)
            elif not re.fullmatch(NAME, parts["arg"]):
                raise ValueError(f"line {number}: expected a named {op} argument")
            node.action = Action(op, arg)
            # Appointments are commitments, even without an explicit fixed marker.
            node.fixed |= op == "attend"
            leaves.append(node)
        else:
            if kind == "goal":
                targets = frozenset(parts["targets"].decode().split(","))
                root = node
            stack.append(node)
    if stack or not leaves:
        raise ValueError("unclosed block or missing steps")
    return Plan(raw, targets, root, nodes, leaves)


def normalize(spans):
    result = []
    for span in sorted(spans, key=lambda s: (s.start, -s.end)):
        if not 0 <= span.start < span.end:
            raise ValueError("invalid span")
        if result and span.start < result[-1].end:
            if span.end > result[-1].end:
                raise ValueError("partial overlap")
            continue
        result.append(span)
    return result


def encode(span: Span, payload: bytes):
    if len(payload) >= span.capacity:
        raise ValueError(f"overflow in {span.key}")
    slots = [MASK] * span.capacity
    slots[:len(payload)] = payload
    slots[len(payload):] = [DELETE] * (span.capacity - len(payload))
    return slots


def assemble(plan: Plan, spans: list[Span], proposals: dict[str, list[int]]) -> bytes:
    """Commit every replacement against the same immutable source coordinates."""
    if spans != plan.select([s.key for s in spans]) or set(proposals) != {s.key for s in spans}:
        raise ValueError("invalid edit regions")
    cursor, pieces = 0, []
    for span in spans:
        slots = proposals[span.key]
        if len(slots) != span.capacity or MASK in slots or DELETE not in slots:
            raise ValueError("unresolved mask, incorrect capacity or missing sentinel")
        pieces.extend([plan.raw[cursor:span.start], bytes(slots[:slots.index(DELETE)])])
        cursor = span.end
    return b"".join([*pieces, plan.raw[cursor:]])
