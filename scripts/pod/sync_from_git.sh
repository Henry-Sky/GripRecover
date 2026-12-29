#!/usr/bin/env bash
# Pod 端代码同步：拉取远程 main 并 rebase 到 pod 分支（pod 分支承载本机的 pyproject/uv.lock 环境差异）。
# 用法: bash scripts/pod/sync_from_git.sh   （等价于 git fetch origin main && git rebase origin/main）
set -euo pipefail
cd /workspace/GripRecover
git fetch origin main
git rebase origin/main
echo "同步完成: $(git log --oneline -1)"
