# 08 环境与运行命令

[研究概览](00_OVERVIEW.md) · [仓库同步与产物管理](09_REPOSITORY_SYNC.md)

短测在本地完成。矩池云实例使用正式配置。

<a id="formal-a-dfme"></a>

## 矩池云正式运行 A × DFME

新实例使用带 PyTorch 的 CUDA 镜像。将 `ATRS-a-dfme-formal.bundle` 和 `ATRS-ML1M-SASRec-seed42-teachers.zip` 上传到 `/root`。进入 `tmux new -As atrs-a-dfme`，在会话里粘贴下面整段。

```bash
(
  set -e -o pipefail
  project=/root/workspace/ATRS-a-dfme-formal
  mkdir -p /root/workspace
  if [ ! -d "$project/.git" ]; then
    git clone --branch codex/random-tail-dfme /root/ATRS-a-dfme-formal.bundle "$project"
  fi

  cd "$project"
  git log -1 --oneline
  weight=runs/gro_first/ml1m_sasrec_seed42/checkpoints/teacher_none_best.pt
  unzip -n /root/ATRS-ML1M-SASRec-seed42-teachers.zip "$weight"
  printf '%s  %s\n' 4d61eaee20323dd29881eaf8d7e4660c62be2aa4a58e9b74d28c23b73ac07ece "$weight" | sha256sum -c -
  python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name(0))'
  bash scripts/run_a_dfme.sh formal
)
```

正式阶段先预热防御方内部代理，再冻结它为每个查询的 8 份 `split` 候选打分。DFME 生成 1,000 条长度为 200 的序列并蒸馏 100 轮，每 20 轮按合成 NDCG@10 保留最佳权重。日志会显示序列生成进度，归档记录防御方的预热查询、选表耗时、恢复历史过滤后的接口效用和最终代理指标。

结束后下载 `/root/workspace/ATRS-a-dfme-formal/atrs-ml1m-sasrec-seed42-a-dfme-100.tar.gz`。本地诊断入口为 `bash scripts/run_a_split_probe.sh`。[CPU 诊断结果](06_RESULTS.md#a-split-probe)

<a id="formal-ablation-dfme"></a>

## 同一实例顺序运行 A、B 和 A+B

将 `ATRS-a-b-dfme-formal.bundle` 和教师 ZIP 上传到 `/root`。进入 `tmux new -As atrs-dfme-ablation`，粘贴下面整段。每组沿用同一个 `split` 编辑预算和 DFME 正式配置。

```bash
(
  set -e -o pipefail
  project=/root/workspace/ATRS-a-b-dfme-formal
  bundle=/root/ATRS-a-b-dfme-formal.bundle
  zip=/root/ATRS-ML1M-SASRec-seed42-teachers.zip
  mkdir -p /root/workspace
  if [ ! -d "$project/.git" ]; then
    git clone --branch codex/random-tail-dfme "$bundle" "$project"
  fi

  cd "$project"
  weight=runs/gro_first/ml1m_sasrec_seed42/checkpoints/teacher_none_best.pt
  unzip -n "$zip" "$weight"
  printf '%s  %s\n' 4d61eaee20323dd29881eaf8d7e4660c62be2aa4a58e9b74d28c23b73ac07ece "$weight" | sha256sum -c -
  bash scripts/run_a_dfme.sh formal all
)
```

已有 A 任务时，使用 `bash scripts/run_a_dfme.sh formal remaining`，依次跑 B、A+B。终端每组完成后打印单组包路径，全部完成后打印合并包 `atrs-ml1m-sasrec-seed42-dfme-all-100.tar.gz` 或 `atrs-ml1m-sasrec-seed42-dfme-remaining-100.tar.gz`。

上一轮同预算随机 `split` 实测 1 小时 43 分。以三次基础运行估算约 5 小时 8 分，另计准备代理、B 离线标定和 A/A+B 的选表开销。正式运行显示序列生成的 ETA，开始蒸馏后另显示训练 ETA。短测使用本地 `bash scripts/run_a_dfme.sh smoke all`。

## 矩池云运行 DFME 排名区间替换对照

使用自己的 CUDA 实例。把 `ATRS-ML1M-SASRec-seed42-teachers.zip` 上传到 `/root`。如果服务器连 GitHub 不稳定，也把 `ATRS-dfme-rank-bands.bundle` 上传到 `/root`。每次从原排名第 101–200 位无放回抽 10 项，比较第 20–30 位换 10 项、第 50–60 位换 10 项，以及两个区间各换 5 项。

```bash
tmux new -As atrs-rank-bands
```

在 tmux 会话内粘贴初始化命令。

```bash
bash -e -o pipefail <<'BASH'
project=/root/workspace/ATRS-dfme-rank-bands
branch=codex/random-tail-dfme
bundle=/root/ATRS-dfme-rank-bands.bundle
mkdir -p /root/workspace
if [ ! -d "$project/.git" ]; then
  if [ -f "$bundle" ]; then
    git clone --branch "$branch" "$bundle" "$project"
  else
    git -c http.version=HTTP/1.1 clone --branch "$branch" \
      https://github.com/powell4322/ATRS.git "$project"
  fi
fi
cd "$project"
git log -1 --oneline

zip=/root/ATRS-ML1M-SASRec-seed42-teachers.zip
weight=runs/gro_first/ml1m_sasrec_seed42/checkpoints/teacher_none_best.pt
printf '%s  %s\n' 12b8258bd3f5a60cf5e52ea6019de520c8a3cc31b038ebca24ac6ae532661304 "$zip" | sha256sum -c -
unzip -n "$zip" "$weight"
printf '%s  %s\n' 4d61eaee20323dd29881eaf8d7e4660c62be2aa4a58e9b74d28c23b73ac07ece "$weight" | sha256sum -c -
python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name(0))'
python -m pip install --timeout 10 --retries 1 tqdm || true
BASH
```

在同一张 GPU 上依次跑双区间、第 20–30 位和第 50–60 位三组。每组使用 1,000 条长度为 200 的序列和 100 轮蒸馏，每 20 轮显示合成 R@10、NDCG@10 并按最佳 NDCG@10 保存权重。各组的结果目录独立，结果包包括过滤后的接口效用、代理全物品排序和查询账本。

```bash
cd /root/workspace/ATRS-dfme-rank-bands &&
bash scripts/run_dfme_random_tail.sh formal all
```

正式结果包是 `/root/workspace/ATRS-dfme-rank-bands/atrs-ml1m-sasrec-seed42-dfme-rank-bands.tar.gz`。单独运行某组时，把 `formal all` 换成 `formal split`、`formal early` 或 `formal late`。按 `Ctrl+B` 再按 `D` 可在后台保留训练，回来用 `tmux attach -t atrs-rank-bands`。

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
