"""The feedback loop: real traces become reviewed failures.

uv run --env-file .env python -m evals.feedback collect [--days 7]
uv run --env-file .env python -m evals.feedback review
"""

import argparse
import sys
from collections.abc import Sequence

from evals.feedback import collect, review

# Langfuse keeps traces for 30 days.
_MAX_DAYS = 30


def _days(text: str) -> int:
    days = int(text)
    if not 1 <= days <= _MAX_DAYS:
        raise argparse.ArgumentTypeError(f"must be from 1 to {_MAX_DAYS}")
    return days


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.feedback")
    commands = parser.add_subparsers(dest="command", required=True)
    collecting = commands.add_parser("collect", help="pick real traces and let the judge look")
    collecting.add_argument("--days", type=_days, default=7, help="how far back to look (1 to 30)")
    commands.add_parser("review", help="decide about the newest batch, in the terminal")
    args = parser.parse_args(argv)
    if args.command == "review":
        return review.main()
    return collect.main(args.days)


if __name__ == "__main__":
    sys.exit(main())
