# 本地环境检查与配置记录

检查日期：2026-12-22。范围：现有全局工具只读检查，自动配置项目内 Python 环境；全局安装由用户手动执行。以下为实际执行结果，不代表 P0 所有项目已验收。

## 现有环境

| 项目 | 实测结果 | 处理 |
| --- | --- | --- |
| 系统与架构 | macOS 27.2.1，arm64 | 可用于本地 CPU 仿真 |
| Xcode 开发工具 | `/Applications/Xcode.app/Contents/Developer`；`xcrun --find clang` 成功 | 已具备，无需安装 |
| Homebrew | 7.0.17-35-gf6daa52，`/opt/homebrew/bin/brew` | 已具备，无需安装 |
| Git | 2.54.0 (Apple Git-157)，`/usr/bin/git` | 已具备，无需安装 |
| uv | 0.11.12，`/opt/homebrew/bin/uv` | 已具备，无需安装 |
| 默认 `python3` | 3.9.6，`/usr/bin/python3` | 保持原样，项目不使用此版本 |
| 已有 uv Python | 3.12.13，`~/.local/share/uv/python/` 下的 arm64 解释器 | 复用现有解释器，无安装或升级 |

`uv python list --only-installed` 还发现已有 3.11.15、3.10.20 和 3.8.20；均未修改。本项目 `.venv` 使用 3.12.13，基础解释器仍位于用户已有的 uv 管理目录，虚拟环境不可跨机器直接复制。

`brew list --versions` 在当前沙箱中触发了 Homebrew 元数据刷新/写锁请求，受写权限限制未完成；没有成功安装、升级或 tap 全局组件。上述可用性结论依据实际二进制版本检查及解释器执行结果，不依赖 brew 包清单。

## 已配置的项目环境

- `pyproject.toml`：可编辑安装的 `src/griprecover/` 包，运行依赖、开发依赖及 Ruff/pytest 配置。
- `.python-version`：`3.12`。
- `uv.lock`：解析后的依赖与分发文件锁定信息。
- `.venv/`：项目专用虚拟环境。
- `uv.toml`：缓存目录 `.cache/uv/`，`python-downloads = "never"`，避免自动安装项目外解释器。
- `.gitignore`：忽略虚拟环境、缓存、凭据文件及数据/训练产物。
- `assets/scenes/smoke.xml` 与 `tests/test_mujoco_smoke.py`：原生 CPU 仿真验证场景与测试。

| 依赖 | 实际安装版本 |
| --- | --- |
| MuJoCo | 4.2.0 |
| NumPy | 2.5.5 |
| PyYAML | 6.0.5 |
| pytest | 9.2.0 |
| Ruff | 0.17.8 |

MuJoCo 4.2.0 的依赖解析同时安装了同版本的 `mujoco-core`、`mujoco-studio`、`mujoco-studio-wasm`，以及 GLFW、PyOpenGL 等依赖，均位于项目环境。Python 包包含所需 MuJoCo 库，无需再通过 brew 安装 MuJoCo。参见 [MuJoCo Python 安装说明](https://mujoco.readthedocs.io/en/stable/python.html)。

## 实际执行与验证

初始化使用以下命令，保留既有指导文件，不创建 Git 仓库：

```bash
uv --cache-dir .cache/uv init --package --name griprecover --python 3.12 --no-python-downloads --no-workspace --vcs none --author-from none --description 'Contact-aware world models and reinforcement learning for dexterous manipulation recovery'
uv add mujoco numpy pyyaml
uv add --dev pytest ruff
uv sync --locked --offline
uv run --locked --offline pytest -q
uv run --locked --offline ruff check .
uv run --locked --offline ruff format --check .
```

首次 PyPI 下载受沙箱 DNS 限制失败，随后通过联网执行成功下载到项目目录。离线锁定同步成功，说明当前本机缓存可以复现安装；新机器首次同步仍需联网。

Ruff 初次检查误扫项目缓存，已在配置中显式排除 `.cache/` 和运行产物目录，未修改第三方依赖源码。最终静态检查和格式检查均通过。

测试结果：`1 passed`。原生仿真 1000 步，时间约 2.0 秒；球心最终高度 `0.029632818157604456 m`，竖直速度约 `1.31e-13 m/s`，最终接触数为 1，状态有限。项目包、YAML 和 `mujoco.viewer` 可导入，`.venv/bin/mjpython` 存在。

## 全局环境的手动安装命令

**本机当前没有必须补装的全局工具。** 不需要改变默认 Python、全局 PATH 或 Git 身份。

若以后在缺少工具的 Mac 上配置，按实际缺失项手动安装：

```bash
# 仅安装缺少的工具；本机 uv、Git 已可用
brew install uv git

# 仅在没有可用 Python 3.12 时安装
brew install python@3.12
```

如需用 Homebrew Python 明确创建项目环境，可在缺少 `.venv` 的新环境中执行：

```bash
uv sync --locked --python "$(brew --prefix python@3.12)/bin/python3.12"
```

`python@3.12` 的官方安装命令及版本化解释器路径见 [Homebrew 配方](https://formulae.brew.sh/formula/python@3.12)。uv 的虚拟环境和锁文件使用方式见 [uv 项目指南](https://docs.astral.sh/uv/guides/projects/)，缓存与下载设置见 [uv 配置说明](https://docs.astral.sh/uv/reference/settings/)。

仅当 `xcode-select -p` 失败时，使用 Apple 提供的安装入口（不是 brew）：

```bash
xcode-select --install
```

## 未完成项与下一步

- Viewer 尚未实际打开并观察；可执行 `uv run --locked python -m mujoco.viewer --mjcf=assets/scenes/smoke.xml` 手动验证。
- 未初始化 Git、创建提交或连接远程仓库。
- 未检查 A800 环境，未安装 GPU 依赖，未启动训练。
- 完成 Viewer 与版本控制准备后，再按指导进入 P1 手模型选型、许可核查和 20-DoF 映射验证。

阶段一后续更新：uv 的缓存与禁止自动下载设置已迁入 `pyproject.toml`，统一声明 Linux CPU 版 PyTorch 索引；Pod 的 uv/Python 放在项目 `.tools/`，不复制 Mac 虚拟环境。
