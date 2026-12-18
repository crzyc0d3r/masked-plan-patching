"""CLI runner for all practical use cases (offline, deterministic, ASCII-safe stdout)."""
from __future__ import annotations

import argparse
import json
from typing import Sequence

from . import USE_CASE_REGISTRY, run_all_use_cases


def _format_human(payload: dict) -> str:
    lines: list[str] = []
    for entry in payload["use_cases"]:
        lines.append(f"=== {entry['title']} ({entry['slug']}) ===")
        lines.append(f"Summary: {entry['summary']}")
        lines.append("Metrics:")
        for key in sorted(entry["metrics"]):
            lines.append(f"  {key}: {entry['metrics'][key]}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Emit structured JSON output.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    parser.add_argument("--budget", type=int, default=5000, help="Search state budget per repair (default: 5000).")
    parser.add_argument("--limit", type=int, default=60, help="Maximum executed leaves per replay (default: 60).")
    parser.add_argument(
        "--only",
        choices=[entry["slug"] for entry in USE_CASE_REGISTRY],
        default=None,
        help="Run a single practical use case by slug.",
    )
    args = parser.parse_args(argv)
    try:
        payload = run_all_use_cases(
            budget=args.budget,
            limit=args.limit,
            seed=args.seed,
            only=args.only,
        )
    except ValueError as exc:
        parser.error(str(exc))

    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=True))
    else:
        print(_format_human(payload), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
