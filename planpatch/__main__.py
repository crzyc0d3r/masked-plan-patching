"""Exercise missed-window diagnosis and replay without external services."""
import argparse
import json

from .repair import repair
from .simulator import Event, Ride, State, World, clock


DEMO = b"""goal visit briefing {
  subgoal commute intent "via slow" {
    step train ride slow expect "C@09:20" intent "take the direct service"
  }
  fixed step meeting attend briefing expect "briefing:C@09:00"
}
"""


def network():
    return World(State("A", 480),
                 (Ride("slow", "A", "C", 480, 560),
                  Ride("local", "A", "B", 480, 505),
                  Ride("link", "B", "C", 510, 530)),
                 (Event("briefing", "C", 540, 540),))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--budget", type=int, default=5000)
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--select", nargs="+", metavar="ID")
    args = parser.parse_args()
    try:
        result = repair(DEMO, network(), args.select, budget=args.budget, limit=args.limit)
    except ValueError as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result.summary(), indent=2))
    else:
        failed = result.before
        print(f"Original: {failed.status} at {result.first_failure}, "
              f"{failed.state.station} {clock(failed.state.time)}")
        print(f"Selected: {', '.join(result.selected) or 'none'}")
        print(result.data.decode(), end="")
        print(f"Result: {result.status} | {result.expanded} states | "
              f"{result.changed_tokens} changed byte tokens | "
              f"{result.completed_preserved:.0%} of completed steps unchanged")
        for step in result.after.records:
            print(f"  {step.step} -> {step.actual}")


if __name__ == "__main__":
    main()
