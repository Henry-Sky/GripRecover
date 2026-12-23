# Mac / Pod 代码与运行同步

已验证容器为 `world-model/henry-workstation-worker-0` 的 `pytorch`，Pod 项目目录为 `/workspace/GripRecover`。代码从 GitHub SSH clone，训练产物留在项目 `outputs/`。本次运行和结果见 [报告](reports/phase-one-comparison.md)。

后台并行训练的预算、守护与启停命令见 [Pod 后台训练](pod-background.md)。

## 代码同步

```bash
# Mac：检查、提交并推送后记录完整提交号
git status --short --branch
git push origin main
git rev-parse HEAD

# Mac 进入 Pod
kubectl --context 'icce-大模型-internal' -n world-model \
  exec -it henry-workstation-worker-0 -c pytorch -- /bin/bash

# Pod：首次获取（目录尚不存在时）
git clone git@github.com:Henry-Sky/GripRecover.git /workspace/GripRecover
cd /workspace/GripRecover
# 已 clone 后更新
git pull --ff-only
git rev-parse HEAD
git status --short --branch
```

两端提交一致、工作树干净后再启动新实验。每次运行将 Git commit 写入 summary 和模型 manifest。报告提交可以晚于实验提交，须保留原实验版本，不能把后续文档版本写成训练源版本。

## 项目内工具与 Python

本次没有安装全局工具，Pod 原系统 Python 3.10 / Torch 2.10 保留。以下示例仅在项目 `.tools/` 安装工具和解释器；已有安装可直接复用：

```bash
cd /workspace/GripRecover
curl -LsSf https://astral.sh/uv/0.11.12/install.sh | \
  env UV_UNMANAGED_INSTALL=/workspace/GripRecover/.tools/bin sh
export UV_PYTHON_INSTALL_DIR=/workspace/GripRecover/.tools/python
export UV_PYTHON_BIN_DIR=/workspace/GripRecover/.tools/bin
UV_PYTHON_DOWNLOADS=manual .tools/bin/uv python install 3.12.13
.tools/bin/uv sync --locked --extra rl
.tools/bin/uv run --locked --extra rl pytest -q
```

项目配置仍禁止自动下载解释器，以上显式下载只用于项目本身。安装目录和禁止修改 shell 配置的方法见 [uv 官方安装选项](https://docs.astral.sh/uv/reference/installer/)。Linux CPU 包索引已写入锁文件；GPU 版本需另设经过验证的 profile。

本次 Pod 的部分包下载超时，使用 Mac 下载的 Linux wheels，经逐个核对 `uv.lock` 哈希后传入，再用项目 uv 本地安装并执行 `uv sync --locked --extra rl --offline`。不更换依赖版本，不复制 Mac 的 `.venv`。

## 输入与结果传输

```bash
# Mac → Pod：基线模型与数据
kubectl --context 'icce-大模型-internal' -n world-model cp \
  outputs/phase_one_mac henry-workstation-worker-0:/workspace/GripRecover/outputs/phase_one_mac -c pytorch

# Pod 中执行固定预算的服务器对比（输出目录须尚不存在）
cd /workspace/GripRecover
.tools/bin/uv run --locked --offline --extra rl python scripts/run_phase_one.py \
  --stage pod --output outputs/phase_one_pod --mac-artifacts outputs/phase_one_mac

# Mac：回传模型与完整评价
kubectl --context 'icce-大模型-internal' -n world-model cp \
  henry-workstation-worker-0:/workspace/GripRecover/outputs/phase_one_pod outputs/phase_one_pod -c pytorch
uv run --locked --extra rl mjpython scripts/preview.py --task reorient \
  --checkpoint outputs/phase_one_pod/reorient/wm_ppo --seed 20000
```

辅助 PPO 目录内包含配套 `worldmodel/`，加载后不依赖旧 Pod 的绝对模型路径。复跑请使用新输出目录，保留上一轮结果。
