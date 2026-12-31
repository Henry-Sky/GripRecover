"""List runnable GripRecover tasks; no synthetic registration before P1."""

import argparse
import json

from common.task_registry import discover_tasks, registration_modules


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keyword", default="")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    tasks = [task for task in discover_tasks() if args.keyword.lower() in task.lower()]
    if args.json:
        print(json.dumps(tasks))
    elif tasks:
        print("\n".join(tasks))
    elif not registration_modules():
        print("No runnable B2_v4 tasks yet: P1 must bind the hand, cube and validated grasp cache.")
    else:
        print("No registered project tasks matched the filter.")


if __name__ == "__main__":
    main()
