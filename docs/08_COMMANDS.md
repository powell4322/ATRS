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

## 分开跑 Random、DFME 和 BECOME

复用已解包的教师。若上一轮仍在同一实例训练，先结束旧训练。新一轮用单独的 `tmux` 会话。

```bash
tmux new -s atrs-gro100
```

进入会话后更新仓库一次。

```bash
cd ~/workspace/ATRS-gro-ml1m-42 && git pull --ff-only
```

按需要一次运行一个命令。三个任务沿用同一 Git 提交，避免归档出自不同版本。

- Random 用 `bash scripts/run_gro_100.sh random`
- DFME 用 `bash scripts/run_gro_100.sh dfme`
- BECOME 用 `bash scripts/run_gro_100.sh become`

Random 和 DFME 在第 20、40、60、80、100 轮显示合成验证 R@10 和 NDCG@10。第 20 轮建立 `*_best.pt`，之后按 NDCG@10 提升更新。默认跑满 100 轮。可用 `surrogate_validation.patience_checks` 设置连续多少次验证无提升时早停。BECOME 沿用各阶段轮次，在阶段末显示两项合成验证指标。每组结束时终端显示真实测试集的全物品指标。

逐轮显示 loss、用时和 ETA。BECOME 的 ETA 对应当前阶段，Random 和 DFME 对应当前代理。每组完成后更新 `result/gro_100/ml1m_sasrec_seed42/` 和 `gro-ml1m-sasrec-seed42-e100.tar.gz`，里面有已经完成的组。Random 和 DFME 的 SVG 曲线可以从日志生成。

```bash
python scripts/plot_training.py runs/gro_100/ml1m_sasrec_seed42/logs/student_gro_random.jsonl
```

## tqdm 终端视图

从 GitHub `main` 取 [tqdm_progress.py](../scripts/tqdm_progress.py)，训练仍使用产生 Random 和 DFME 结果的提交 `f435d73`。已恢复教师权重后，在 `tmux` 运行。

```bash
(
  set -e -o pipefail
  cd ~/workspace/ATRS-gro-ml1m-42
  git fetch origin
  git show origin/main:scripts/tqdm_progress.py > "$HOME/workspace/ATRS-tqdm-progress.py"
  git switch --detach f435d73
  python -m pip install tqdm || true
  bash scripts/run_gro_100.sh become 2>&1 | python "$HOME/workspace/ATRS-tqdm-progress.py"
)
```

进度条使用训练已有的逐轮记录。BECOME 每个阶段单独显示进度，阶段末保留合成 R@10、NDCG@10，终端继续显示最终全物品指标。训练 JSONL 和原始控制台日志走原来的保存路径。

## 本机检查

在本地项目根目录用 PowerShell 执行。

```powershell
& .venv\Scripts\python.exe -m pytest -q
& .venv\Scripts\python.exe scripts\smoke.py --device cpu
```
