#!/usr/bin/env bash
# P0: static checks, unit tests and CLI help. P1: add --gpu for real yaw smoke.
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR="$PWD/.uv-cache"
uv run --locked ruff check common mac pod configs scripts tests
uv run --locked pytest -q
uv run --locked python scripts/list_envs.py
uv run --locked python scripts/train.py --help
uv run --locked python scripts/play.py --help
uv run --locked python scripts/eval/eval_yaw.py --help
if [[ "${1:-}" == "--gpu" ]]; then
  uv run --locked python scripts/train.py Mjlab-B2v4-Cube-Yaw \
    --env.scene.num-envs 256 --agent.max-iterations 2 --agent.save-interval 1 \
    --agent.run-name verify
elif [[ $# -gt 0 ]]; then
  echo "Usage: bash tests/verify.sh [--gpu]" >&2
  exit 2
fi
