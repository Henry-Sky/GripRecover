#!/usr/bin/env bash
# Pod 端同步 main；保留本地 pyproject.toml / uv.lock 的未提交依赖源差异。
# 若上游修改了这些本地文件，Git 会停止合并，不覆盖本地配置。
set -euo pipefail
cd /workspace/GripRecover
git fetch origin main
git merge --ff-only origin/main
echo "同步完成: $(git log --oneline -1)"
