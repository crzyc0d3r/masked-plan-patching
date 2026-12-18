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

![The patcher searches only masked byte ranges and verifies the entire spliced plan before accepting a repair.](docs/architecture.svg)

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

## Practical Use Cases

Three standalone offline workflows under `use_cases/` exercise different parts of
`planpatch.segments`, `planpatch.simulator`, `planpatch.detect`, and
`planpatch.repair` on multi-step operational scenarios:

1. **Field-Service Dispatch Recovery (`use_cases/field_service_dispatch_recovery.py`)**:
   Runs automatic causal diagnosis (`diagnose`) and masked repair (`repair`) across
   delayed express legs, misrouted transfers, stale staging waits, and an immutable
   `fixed` escort fault. Clears invalidated `via <route>` subgoal hints while
   preserving prior completed visits and fixed commitments byte-for-byte, compared
   against a full-plan regeneration baseline built on the same transition rules.
2. **Coupled Multi-Span Cold-Chain Corridor Repatching (`use_cases/cold_chain_corridor_repatching.py`)**:
   Jointly repairs two and three disjoint transit spans separated by immutable
   UTF-8 thermal and customs wait checkpoints (including CRLF line endings).
   Compares joint multi-span `repair` against a greedy sequential per-span baseline
   that traps itself in locally-earlier dead ends on two corridors and picks a
   longer 3-action route on the third.
3. **Timetable Contingency Audit with Adaptive Scope Escalation (`use_cases/contingency_scope_audit.py`)**:
   Stress-tests a two-event operational plan against delays, corridor closures,
   immutable faults, and tight search budgets. When a terse step's `2|R|` byte
   capacity cannot fit a two-hop detour, the auditor escalates to the enclosing
   unprotected `subgoal` via `Plan.select` ancestor collapsing while verifying
   atomic byte-for-byte rollback on infeasible, abstained, and budget-capped shocks.

Run all three workflows offline (text summary or structured JSON):

```sh
python -m use_cases
python -m use_cases --json
python -m use_cases --only cold_chain_corridor_repatching --json
```

## Benchmarks

Run the offline benchmark suite (pre-built typed fixtures excluded from timed
loops, wall-clock timings via `time.perf_counter()`, isolated peak heap memory
via `tracemalloc`, symmetric baseline comparisons, and multi-scale timetable
routing):

```sh
python -m benchmarks.bench_use_cases
python -m benchmarks.bench_use_cases --json --runs 20 --seed 42
```

Measured locally on Python 3.13 (Windows, standard library only, `--runs 20 --seed 42`);
`Throughput (ops/s)` reports full scenario-batch executions per second (4 dispatch
incidents, 3 cold-chain corridors, or 7 contingency shocks). Quality metrics and
expanded state counts are deterministic for a fixed seed, while wall-clock latencies
vary with hardware and system load:

| Use Case | Mean (ms) | p50 (ms) | p95 (ms) | Throughput (ops/s) | Peak Mem (KiB) | Baseline Mean (ms) | Deterministic Quality Summary |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `field_service_dispatch_recovery` | 2.66 | 2.64 | 2.81 | 375.8 | 139.41 | 2.04 | 3/3 repairable recovered, 1/1 fixed abstained; 83.1% lower byte churn (105 vs 620 tokens), 66.7% vs 0% completed preserved, 100% vs 0% fixed bytes intact, 67 vs 138 states |
| `cold_chain_corridor_repatching` | 7.42 | 7.36 | 7.77 | 134.7 | 206.70 | 2.47 | 3/3 (100%) vs 1/3 (33.3%) greedy feasibility; strictly better on 3/3 corridors (2 vs 3 actions on non-dead-end relay); 100% UTF-8/CRLF checkpoint preservation (364 vs 54 states) |
| `contingency_scope_audit` | 2.81 | 2.65 | 3.68 | 355.3 | 86.01 | 1.71 | 3/6 broken shocks recovered (all 3 repairable, +2 via subgoal escalation) vs 1/6 step-only; 100% atomic rollback across 3 unrepairable/abstention/budget shocks (82 vs 38 states) |

Multi-scale timetable search (`contingency_scope_audit`, 3 repairable shocks, `--runs 10 --seed 42`):

| Scale Tier | Total Routes Across Shocks | Mean (ms) | p95 (ms) | Total Expanded States |
| --- | ---: | ---: | ---: | ---: |
| `small` | 11 | 1.62 | 1.69 | 57 |
| `medium` | 65 | 2.65 | 2.67 | 115 |
| `large` | 137 | 5.13 | 5.30 | 186 |

## Code map

| File | Responsibility |
| --- | --- |
| `planpatch/__init__.py` | Package description. |
| `planpatch/__main__.py` | Timetable fixture, command options, text and JSON output. |
| `planpatch/segments.py` | Typed grammar, tree, field offsets, editable intervals and mask decoding. |
| `planpatch/simulator.py` | World validation, transitions, observations and execution trace. |
| `planpatch/detect.py` | Failure attribution and invalidated intent fields. |
| `planpatch/repair.py` | Joint search, proposal rendering, replay checks and metrics. |
| `use_cases/__init__.py` | Practical use-case registry and combined offline runner. |
| `use_cases/__main__.py` | CLI entrypoint (`python -m use_cases [--json]`). |
| `use_cases/_common.py` | Strict input validation, defensive copying and protected-byte audit helpers. |
| `use_cases/field_service_dispatch_recovery.py` | Field-service dispatch SLA recovery and full-plan replanning baseline. |
| `use_cases/cold_chain_corridor_repatching.py` | Coupled multi-span cold-chain repatching and greedy per-span baseline. |
| `use_cases/contingency_scope_audit.py` | Contingency shock audit, subgoal-scope escalation and atomic rollback checks. |
| `benchmarks/__init__.py` | Benchmark package entrypoint. |
| `benchmarks/bench_use_cases.py` | Offline timing, isolated `tracemalloc` memory, baseline and scaling benchmarks. |
| `tests/__init__.py` | Test package marker. |
| `tests/test_segments.py` | Token integrity, capacity, malformed input and selection conflicts. |
| `tests/test_replay.py` | State transitions, diagnosis, stopping rules and rejection of invalid proposals. |
| `tests/test_repair.py` | End-to-end repairs, disjoint gaps, route preferences and rollback. |
| `tests/test_use_cases.py` | Use-case invariants, baseline checks, copy isolation, validation and benchmark tests. |

## Research scope

This project models the repair protocol from Kumar et al.,
[Plan-and-Patch: Diffusion Language Models for Agentic Planning](https://arxiv.org/abs/2610.10786).
See the [full text](https://arxiv.org/html/2610.10786v1), sections 3–4 and
Appendix A.2.2, for addressable regions, variable-length patching and
re-execution. The byte tokenizer, failure rules, finite timetable and
bounded search are local design choices. The simulator does not train
a neural diffusion model or reproduce the paper's benchmark scores.
