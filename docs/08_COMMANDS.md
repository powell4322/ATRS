# 08 环境与运行命令

[研究概览](00_OVERVIEW.md) · [仓库同步与产物管理](09_REPOSITORY_SYNC.md)

## 矩池云一次跑完 GRO

在自己租用的 CUDA 实例上先开一个 `tmux` 会话。

```bash
tmux new -s atrs-gro
```

进入会话后粘贴整段命令。脚本下载并校验教师包，按 Random、DFME、BECOME 的顺序跑 ML-1M + SASRec、seed 42。前两组各 400 轮，BECOME 沿用原阶段设置。

```bash
bash -e -o pipefail <<'BASH'
project="$HOME/workspace/ATRS-gro-ml1m-42"
if [ ! -d "$project/.git" ]; then
  mkdir -p "$HOME/workspace"
  git clone https://github.com/powell4322/ATRS.git "$project"
else
  git -C "$project" pull --ff-only
fi
bash "$project/scripts/run_gro_400.sh"
BASH
```

三组完成后，从 JupyterLab 文件栏下载 `workspace/ATRS-gro-ml1m-42/gro-ml1m-sasrec-seed42-e400.tar.gz`。包内有三组指标、配置和 manifest。

按 `Ctrl+B` 再按 `D` 可退出 tmux 界面，回来用 `tmux attach -t atrs-gro`。任务中断后直接在项目目录运行 `bash scripts/run_gro_400.sh`，已完成的组通过校验后会跳过。

## 本机检查

在本地项目根目录用 PowerShell 执行。

```powershell
& .venv\Scripts\python.exe -m pytest -q
& .venv\Scripts\python.exe scripts\smoke.py --device cpu
```
