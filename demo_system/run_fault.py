"""Start a fault as a user would meet it: set the load, switch it on, print the question.

uv run python -m demo_system.run_fault 3      # start fault 3
uv run python -m demo_system.run_fault --clear
"""

import argparse
import os
import sys
from collections.abc import Callable

from demo_system.ground_truth import load_faults
from demo_system.stack import StackClient, StackUrls, set_load_profile
from demo_system.verify import Stack


def run(argv: list[str], stack: Stack, load: Callable[[str], None]) -> int:
    faults = load_faults()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fault", nargs="?", type=int, choices=[f.id for f in faults])
    parser.add_argument("--clear", action="store_true", help="switch every fault off")
    args = parser.parse_args(argv)
    if args.clear == (args.fault is not None):
        parser.error("give a fault id or --clear")

    if args.clear:
        errors = []
        for service in sorted({f.service for f in faults}):
            try:
                stack.set_fault(service, None)
            except Exception as error:  # one dead service must not keep the other faults on
                errors.append(f"{service}: {error}")
        try:
            load("normal")
        except Exception as error:
            errors.append(f"load: {error}")
        for line in errors:
            print(f"could not clear {line}", file=sys.stderr)
        if errors:
            return 1
        print("All faults cleared, load back to normal.")
        return 0

    fault = next(f for f in faults if f.id == args.fault)
    # Fault first: if the service is unreachable we must not be left at peak load with no fault.
    stack.set_fault(fault.service, fault.switch)
    load(fault.load_profile)
    print(f"Fault {fault.id} is on ({fault.load_profile} load). Give it a few minutes, then ask:")
    print(f"\n  {fault.symptom_question}\n")
    return 0


def main() -> int:
    token = os.environ.get("FAULT_ADMIN_TOKEN", "")
    if not token:
        print("FAULT_ADMIN_TOKEN must be set", file=sys.stderr)
        return 2
    stack = StackClient(StackUrls.from_env(os.environ), token)
    try:
        return run(sys.argv[1:], stack, set_load_profile)
    finally:
        stack.close()


if __name__ == "__main__":
    sys.exit(main())
