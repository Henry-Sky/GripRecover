"""Start/status/stop a project-local tmux training guardian on the Pod."""

import argparse
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

import yaml

from griprecover.training.guardian import ROOT, Guardian, read_json
from griprecover.training.runtime import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("start", "run", "supervise", "status", "stop")
    )
    parser.add_argument(
        "--plan", type=Path, default=ROOT / "configs/training/pod_background.yaml"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/pod_parallel")
    parser.add_argument("--session", default="griprecover-training")
    parser.add_argument("--gpu-config", type=Path)
    args = parser.parse_args()
    directory = args.output.resolve()
    if args.action == "status":
        print(
            json.dumps(
                read_json(directory / "status.json", {"state": "not_started"}), indent=2
            )
        )
    elif args.action == "stop":
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "stop.request").touch()
        print("Stop requested; guardian will terminate its current process group.")
    elif args.action == "run":
        try:
            if args.gpu_config:
                from griprecover.training.gpu_guardian import GPUGuardian

                GPUGuardian(args.gpu_config, directory).run()
            else:
                Guardian(yaml.safe_load(args.plan.read_text()), directory).run()
        except BlockingIOError:
            raise SystemExit(73) from None
    elif args.action == "supervise":
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "guardian.log").open("a") as stream:
            for attempt in range(3):
                write_json(
                    directory / "supervisor.json",
                    {
                        "pid": __import__("os").getpid(),
                        "guardian_attempt": attempt + 1,
                        "updated_at": time.time(),
                    },
                )
                code = subprocess.call(
                    [
                        sys.executable,
                        __file__,
                        "run",
                        "--plan",
                        str(args.plan),
                        "--output",
                        str(directory),
                    ]
                    + (
                        ["--gpu-config", str(args.gpu_config.resolve())]
                        if args.gpu_config
                        else []
                    ),
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    cwd=ROOT,
                )
                if code in (0, 73):
                    break
                if attempt == 2:
                    state = read_json(directory / "status.json", {})
                    write_json(
                        directory / "status.json",
                        {
                            **state,
                            "state": "guardian_failed",
                            "returncode": code,
                            "updated_at": time.time(),
                        },
                    )
                else:
                    time.sleep(5)
    else:
        if (
            subprocess.run(
                ["tmux", "has-session", "-t", args.session], capture_output=True
            ).returncode
            == 0
        ):
            raise SystemExit(
                "Training tmux session already exists; inspect status first"
            )
        directory.mkdir(parents=True, exist_ok=True)
        command = shlex.join(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "supervise",
                "--plan",
                str(args.plan.resolve()),
                "--output",
                str(directory),
            ]
            + (
                ["--gpu-config", str(args.gpu_config.resolve())]
                if args.gpu_config
                else []
            )
        )
        subprocess.run(
            ["tmux", "new-session", "-d", "-s", args.session, "-c", str(ROOT), command],
            check=True,
        )
        print(
            json.dumps(
                {"session": args.session, "status": str(directory / "status.json")},
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
