# Masked plan patching

A train can run exactly as planned and still make an appointment impossible.
This offline planner traces a failure back to the step that caused it, searches
for replacement actions, and replays the entire result before accepting a change.

## Quickstart

Use Python 3.11 or newer. Everything runs locally with the standard library.
No installation, keys, or remote services are required.

```sh
python -m planpatch
python -m planpatch --json
python -m planpatch --budget 1
python -m planpatch --select commute train
python -m unittest discover -s tests -v
```

The example starts at A at 08:00. The direct train reaches C at 09:20,
twenty minutes after a fixed briefing. The trace identifies the train as
the cause. The solver takes the 08:00 local to B, arrives at 08:25, and
takes the 08:30 connection to C. Arrival at 08:50 leaves ten minutes before
the briefing. Its original instruction survives byte for byte.

The JSON report includes the first failed step, selected regions, final
plan, search cost and two preservation measures. Changed tokens count
positional byte differences plus unequal tails within each selected region.
The completed-step fraction counts originally successful steps executed
successfully again with the same ID and identical source bytes. An empty
history or a rollback scores 1.0. In this example, the single previously
completed step was the slow train, so a successful edit scores 0.0.

## How a repair works

```mermaid
flowchart TD
    A["Original UTF-8 plan"] --> B["Parse tree and byte offsets"]
    B --> C["Replay from start"]
    C --> D{"Traceable cause or explicit IDs?"}
    D -->|No| E["Return original"]
    D -->|Yes| F["Validate and merge regions"]
    F --> G["Search all gaps with fixed steps"]
    G -->|Impossible or over budget| E
    G --> H["Splice original slices once"]
    H --> I{"Reparse and replay from start"}
    I -->|Rejected| G
    I -->|Goal reached| J["Return verified plan"]
```

Each UTF-8 byte is a token. Offsets use half-open intervals. Nested selections
collapse to their ancestor. A region of length *n* receives *2n* mask
positions, including at least one reserved delete sentinel. Its first sentinel
ends that replacement independently of all other regions. Sentinels live
outside the byte alphabet. Unresolved masks, missing sentinels, and
overlapping edits that cross boundaries are invalid.

A bounded best-first search carries the station, clock, attended events,
position in the preserved program, remaining space in the current gap and
execution cost. At a gap the planner can add a feasible ride, wait until
a departure or opening, or close the gap. Choosing an early arrival does
not commit it to that branch. Later fixed actions can force a different
choice. Equivalent states retain the best rank, first by inserted action
count, then last ride arrival time, then route IDs. Search defaults to
5,000 expanded states and execution to 60 leaves. Exceeding the budget
returns `budget_exhausted`. Exhausting all options returns `infeasible`.
Either preserves the original data.

## Plan language

```text
goal visit briefing {
  subgoal commute intent "via slow" {
    step train ride slow expect "C@09:20" intent "take the direct service"
  }
  fixed step meeting attend briefing expect "briefing:C@09:00"
}
```

- A single goal names one or more comma-separated event IDs. Blocks
  contain steps or nested subgoals. Every node has a distinct name.
  Names start with an ASCII letter and can include digits, hyphens and
  underscores. Blank lines, indentation, UTF-8 text and line endings
  survive outside selected spans.
- A step uses `ride ROUTE`, `wait HH:MM` or `attend EVENT`. Rides are
  directed. Boarding includes waiting until departure. Attendance includes
  waiting for the window to open. Windows include both endpoints.
  A wait must advance time. Travel stays within one day.
- Optional `expect` and `intent` values are JSON strings. A ride or wait
  reports `station@HH:MM`. Attendance prepends the event ID and a colon.
  The only automatically invalidated ancestor hint is `via ROUTE` when
  that ride caused a failure. The solver clears the hint to an empty string.
- Prefixing a step or subgoal with `fixed` protects its subtree. All
  attendance steps are protected. The automatic detector follows a wrong
  station to the last station change and a missed deadline to its
  crossing. It abstains if the evidence is insufficient or immutable.
  For controlled experiments, select editable node IDs or `ID.intent`
  fields explicitly. A whole selected subgoal can be regenerated.
- The API rejects malformed original plans and invalid selections with
  `ValueError`. Proposed repairs are provisional until the complete plan
  parses, preserves protected data, and reaches its goal from the start.

## Use a custom network

```python
from planpatch.repair import repair
from planpatch.simulator import Event, Ride, State, World

world = World(State("A", 480),
              (Ride("late", "A", "B", 490, 560),
               Ride("fast", "A", "B", 485, 535)),
              (Event("review", "B", 540, 545),))
raw = b"""goal day review {
  step train ride late expect "B@09:20"
  fixed step appointment attend review
}
"""
result = repair(raw, world)
assert result.status == "repaired"
print(result.data.decode())
```

## Code map

| File | Responsibility |
| --- | --- |
| `planpatch/__init__.py` | Package description. |
| `planpatch/__main__.py` | Timetable fixture, command options, text and JSON output. |
| `planpatch/segments.py` | Typed grammar, tree, field offsets, editable intervals and mask decoding. |
| `planpatch/simulator.py` | World validation, transitions, observations and execution trace. |
| `planpatch/detect.py` | Failure attribution and invalidated intent fields. |
| `planpatch/repair.py` | Joint search, proposal rendering, replay checks and metrics. |
| `tests/__init__.py` | Test package marker. |
| `tests/test_segments.py` | Token integrity, capacity, malformed input and selection conflicts. |
| `tests/test_replay.py` | State transitions, diagnosis, stopping rules and rejection of invalid proposals. |
| `tests/test_repair.py` | End-to-end repairs, disjoint gaps, route preferences and rollback. |

## Research scope

This project models the repair protocol from Kumar et al.,
[Plan-and-Patch: Diffusion Language Models for Agentic Planning](https://arxiv.org/abs/2610.10786).
See the [full text](https://arxiv.org/html/2610.10786v1), sections 3–4 and
Appendix A.2.2, for addressable regions, variable-length patching and
re-execution. The byte tokenizer, failure rules, finite timetable and
bounded search are local design choices. The simulator does not train
a neural diffusion model or reproduce the paper's benchmark scores.
