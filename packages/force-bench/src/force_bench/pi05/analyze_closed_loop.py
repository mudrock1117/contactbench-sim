"""Offline analysis for saved pi0.5 closed-loop diagnostics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .closed_loop_diagnostics import analyze_rollout


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("rollout")
    parser.add_argument("--output")
    parser.add_argument("--robot-contact-threshold-n", type=float, default=0.1)
    parser.add_argument("--context-s", type=float, default=1.0)
    parser.add_argument("--action-jump-threshold-mm", type=float, default=5.0)
    args = parser.parse_args(argv)
    if args.robot_contact_threshold_n < 0:
        parser.error("--robot-contact-threshold-n must be nonnegative")
    if args.context_s <= 0 or args.action_jump_threshold_mm < 0:
        parser.error("context must be positive and jump threshold nonnegative")
    report = analyze_rollout(
        args.rollout,
        robot_contact_threshold_N=args.robot_contact_threshold_n,
        context_s=args.context_s,
        action_jump_threshold_mm=args.action_jump_threshold_mm)
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    print(text, end="")
    if not report.get("available", False):
        raise RuntimeError(report.get("reason", "rollout diagnostics unavailable"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
