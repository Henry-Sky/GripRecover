# Git 与 GitHub 配置记录

## 仓库信息

- GitHub 仓库：[Henry-Sky/GripRecover](https://github.com/Henry-Sky/GripRecover)，可见性 Private。
- 主分支：`main`。
- SSH 远端：`git@github.com:Henry-Sky/GripRecover.git`。
- 本地首次提交：`7bc5ee0`，`chore: initialize GripRecover simulation and Hold baseline`。
- 复用已有 Git 提交身份与 SSH 认证；SSH 已确认对应 `Henry-Sky`。未安装 `gh`，未修改全局 Git/SSH 配置。

初始版本包含源码、配置、测试、研究文档、Python/依赖锁定信息及 MIT 授权的 Wuji 资产，62 个文件约 2.9 MB。提交前 38 项测试通过，Ruff 检查、格式检查通过；文件清单检查未发现配置的凭据特征。

## 忽略规则与第三方文件

`.gitignore` 排除 `.venv/`、`.cache/`、测试缓存、Python 字节码、`.env`、SSH/AWS 目录、私钥文件，以及 `outputs/`、`data/`、`checkpoints/`、`wandb/`、`runs/`。

`.gitattributes` 为项目文本设置 LF，允许 Markdown 的行尾双空格，并将 STL 标为二进制。上游 `third_party/` 文件关闭文本换行转换，避免跨平台 checkout 改变来源校验值。

Wuji 网格整体体积较小，本次直接纳入普通 Git，保留其 MIT 许可和 [第三方来源说明](../THIRD_PARTY_NOTICES.md)，无需 Git LFS。当前未为项目原创部分另行选择开源许可。

## 常用命令

```bash
# 获取代码
git clone git@github.com:Henry-Sky/GripRecover.git
cd GripRecover
uv sync --locked

# 检查本地与远端
git status --short --branch
git remote -v
git fetch origin
git log --oneline --decorate -5

# 完成一次经检查的变更后提交与推送
git diff
git add <本次需要提交的文件>
git diff --cached --check
git diff --cached --stat
git commit -m "<说明具体变更>"
git push origin main

# 下载远端更新，避免自动生成合并提交
git pull --ff-only
```

首次推送使用 `git push -u origin main` 建立跟踪。验收时应检查本地 `HEAD` 与远端 `refs/heads/main` 的提交 ID 一致，并确认工作树干净。

历史环境报告与此前实验中的 `git_commit: null` 保持原记录；它们对应初始化 Git 之前的真实运行。后续评估脚本会读取实际 Git commit。
