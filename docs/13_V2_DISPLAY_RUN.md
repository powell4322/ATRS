# ATRS V2 首批展示实验 · 矩池云运行说明

## V3 五组过夜队列

`bash scripts/run_v3.sh <references目录> <教师ZIP>` 按 M10、C-only、A-Pers+C、B-Stable+C、A+B+C 顺序运行。五组共用 ML-1M、SASRec、seed 42、10 项编辑预算和 100 轮日程。M10 使用已归档的随机轨迹与 Clean 监督。其余四组各自续写。A-Pers 的全局排名先验从 2,048 个不同训练用户各采一条训练前缀估计，校准与当前请求都使用过滤前的全目录排名。候选和外部响应仍在完整历史过滤后构造。C-only 在效用可行候选中以独立随机流均匀选择，B-Stable 使用 E01 的五组热度 TV，联合策略用候选零限制代价和 TV，再按 A-Pers 选表。

启动时自动预检，单组预检失败或运行失败会写明原因。重跑原命令会复用已评分组及完成训练的权重。中断在轮次内的单组从头开始，旧目录保留为 `.partial-*`。结果在 `runs/v3_ml1m_sasrec_seed42/SUMMARY.md`，正式报告同步写入 `docs/ATRS_V3_ACCEPTANCE.md`。轻量指标包 `atrs-v3-ml1m-sasrec-seed42-metrics.tar.gz` 用于验收，完整包保留权重、逐用户读数和查询记录。预计五组纯训练约 11 小时 40 分，还需计入候选生成、评分和归档。

E00 已完成正式训练及评分。E01–E07 的教师侧验证和归档统计见 [E00–E08 实验台账](../result/v2_all_replay/ml1m_sasrec_seed42/README.md)。

## E00 正式 Clean 参照

E00 沿用 `display_utility_v1`，经完整历史过滤后返回原始 Top-100。它同历史随机 split、约束 A+B 共用展示接口、冻结教师和 DFME 训练组件。运行器校验正式配对清单、配置、数据、教师和学生初始化的 SHA-256。两组历史正式结果的清单和归档终点随 Git 提供。

正式计划为 100 轮，1,000 条长度为 200 的序列，200,000 次请求，199,000 条有效训练行，每轮 1,555 次更新。共用历史的初始物品和随机种子，每条后续轨迹由自己的 Clean 展示响应生成。每 20 轮使用合成终端验证，保存第 80、100 轮和最早达到验证 NDCG 最大值的 best。最终在测试折 6,040 名用户上报告教师与学生的真实 Recall@10、NDCG@10，以及诊断用 Agr@10。历史编辑组的 E100 对照根据归档终点计算 seed 42 的描述性抑制率。

在矩池云用历史镜像的 PyTorch `2.6.0+cu124`。将 Git bundle 克隆到自己的运行目录，使用已有教师 ZIP 中的 `teacher_none_best.pt`。数据已经随 Git 提供。学生在 CPU 上初始化，CPU 数值内核可以影响逐字节初态。以下 AVX2 和 MKL 兼容设置已在 Linux 上复现历史初态 `c8471cb7…`。在仓库根执行以下命令。

```bash
set -euo pipefail
weight=runs/gro_first/ml1m_sasrec_seed42/checkpoints/teacher_none_best.pt
unzip -n /root/ATRS-ML1M-SASRec-seed42-teachers.zip "$weight"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=COMPATIBLE
python -u scripts/run_v2_e00.py --mode check --device cuda
python -u scripts/run_v2_e00.py --mode formal --device cuda \
  --output runs/v2_e00/ml1m_sasrec_seed42 2>&1 | tee e00.log
```

预检退出码为零并打印 `E00 READY` 后才开始训练。运行目录的 `status.json` 从 `RUNNING` 更新至训练 `COMPLETED` 和最终 `EVALUATED`。故障会记录 `BLOCKED` 及错误。`e00_manifest.json` 记录冻结配置与训练产物，`scores.json` 和 `SUMMARY.md` 记录最终评分，`clean/progress.jsonl` 记录每轮损失、时间及合成验证，`clean/checkpoints` 保留快照。训练已有正式清单且评分尚未写出时，可将 `--mode formal` 改为 `--mode evaluate` 用原目录补评。复跑训练用新目录。

评分完成后，从仓库根打包可下载的结果。给本地保留可复评的完整包时，可另外打包整个运行目录。

```bash
run=runs/v2_e00/ml1m_sasrec_seed42
tar -czf atrs-ml1m-sasrec-seed42-e00-metrics.tar.gz -C "$run" \
  status.json e00_manifest.json scores.json SUMMARY.md clean/cell.json clean/progress.jsonl
tar -czf atrs-ml1m-sasrec-seed42-e00-full.tar.gz -C "$(dirname "$run")" "$(basename "$run")"
```

## E07 仅换序正式比较

一组 100 轮训练，沿用 E00 的 199,000 条训练前缀、1,000 条合成验证前缀、Top-100 成员、学生初始权重和验证日程。程序核验完整 E00 存档，将每个列表中的第 20–30 和 50–60 位各抽五个位置，把这些位置按排名排序，循环移动原有物品。这是验证回放里的同一规则。程序逐条核对十个变动位置、有序前十、成员、历史过滤及轨迹摘要。训练列表来自归档，生成阶段无需额外调用教师。

在矩池云仓库根运行 `bash scripts/run_rank_only.sh 2>&1 | tee rank-only.log`。脚本优先读取原 `/root/workspace/ATRS-v2-e00/runs/v2_e00/ml1m_sasrec_seed42`。原目录不可用时，从 `/root/atrs-ml1m-sasrec-seed42-e00-full.tar.gz` 提取所需文件。Clean 教师从已有教师 ZIP 提取。可以用 `ATRS_CLEAN_RUN`、`ATRS_E00_ARCHIVE` 和 `ATRS_TEACHER_ZIP` 指定其他资产路径。沿用 `2.6.0+cu124` 镜像，正式预检会检查学生初态；本地可对同一入口运行 `python scripts/run_rank_only.py --mode smoke --clean-run <E00 目录> --output <新目录>`，需先在环境配置 `PYTHONPATH=src`。

结果在 `runs/rank_only_v1/ml1m_sasrec_seed42/`。第 100 轮为主读数，第 80 轮检查方向。两份 E00 权重直接参与同批用户评分。`SUMMARY.md` 报告两项真实推荐指标、Agr@10、接口 NDCG@50 和逐用户配对区间。脚本生成 `atrs-ml1m-sasrec-seed42-rank-only-e100-metrics.tar.gz` 和同名 `-full.tar.gz`。复评完整包时一并保留 E00 包及清单所指的两个参考权重。

## E05 仅低代价替换的续跑

在另一个工作目录运行 `bash scripts/run_cost_only_after_rank.sh`。它等待 `atrs-rank-only` 退出，确认结果为 `EVALUATED`，再复用已经准备好的 E00 数据和冻结教师。仅运行这一组时，可用 `bash scripts/run_rank_only.sh cost_only`。沿用同样的 E00 轨迹、初态、100 轮日程与两个 split 区间。在每条固定前缀上从过滤历史后的第 101–200 位构造八个候选，选择教师尾部相关性代价最低的列表。候选和代价与 E05 验证回放一致。这样衡量成员替换造成的监督变化，后续前缀固定。

结果写入 `runs/cost_only_v1/ml1m_sasrec_seed42/`，自动生成 `atrs-ml1m-sasrec-seed42-cost-only-e100-metrics.tar.gz` 和 `atrs-ml1m-sasrec-seed42-cost-only-e100-full.tar.gz`。第 100 轮是主结果，逐用户差值为仅低代价替换减 Clean。

## 固定 E00 前缀的 Random Split

`bash scripts/run_rank_only.sh fixed_random_split` 使用 E00 的原始前缀和训练日程。对每份响应返回低代价组八个候选中的候选零，由相同的 Random Split 规则从原排名第 101–200 位选十个供体。两组使用相同的两个替换区间、预算、数据与初态。有序前十逐用户核对。第 100 轮是主读数，第 80 轮用于检查方向。

如当前实例保留 `ATRS-v2-cost-only` 的正式权重，脚本会自动读取它们，输出「低代价替换减固定 Random Split」的逐用户差值和 95% 区间。可用 `ATRS_COST_ONLY_RUN` 指定结果目录。结果位于 `runs/fixed_random_split_v1/ml1m_sasrec_seed42/`，评分完成后从仓库根下载 `atrs-ml1m-sasrec-seed42-fixed-random-split-e100-metrics.tar.gz`。

## E01–E07 教师侧回放

本次运行回答一个可直接检验的问题。在同一真实用户、同一教师、同样十个供体的条件下，改变替换位置，会让多少真实目标掉出前 20、50 或 100？默认运行验证集，先看尾部效用和受影响的相邻边，再决定是否值得投入下一阶段的代理实验。

| 条件 | 替换位置（从 1 计） | 主要读数 |
| --- | --- | --- |
| Clean | 保留原始 Top-100 | 真实留一目标的 Recall、NDCG 及按排名段的曝光 |
| 随机 split | 20–30、50–60 各随机 5 项 | 同用户、同预算基线 |
| near_head | 11–20 全部替换 | 连续 10 项触及 11 条相邻边 |
| dispersed | 13、18、23、28、33、38、43、48、53、58 | 分散 10 项触及 20 条相邻边 |

编辑组在完整历史过滤后的排名 101–200 中共用十个供体。程序逐用户核验供体集合、十个不同的编辑位置、物品唯一性、历史排除和有序前十。连续和分散两组也改变了平均编辑名次，分别为 15.5、35.5。若需要解释间距效应，后续可在同一平均深度加入 31–40 连续组。

## 共用展示入口

教师展示比较、验证集回放和冻结权重评分都通过 [RankingOracle.for_display](../src/atrs/api.py) 构造响应。Clean 省略 `editor`，随机 split 和 A+B 注入各自的编辑器。所有策略先排除完整请求历史，再对合法物品排序。编辑器只能从本次合法候选池返回固定数量的唯一物品 ID。池不足时返回 Clean 列表并记录回退。默认返回 Top-100，冻结权重的前十评分显式使用 `k=10`。

## 从上传包运行

在带 CUDA 的 PyTorch 镜像运行，Python 至少 3.10，PyTorch 2.3 至 2.x。将本地生成的 atrs-v2-display.zip 上传到实例持久磁盘，进入文件所在目录。包内含代码、ML-1M 原始字节和本次冻结的教师权重。

```bash
set -e
unzip -q atrs-v2-display.zip -d atrs-v2-display
cd atrs-v2-display
sha256sum -c SHA256SUMS
python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.__version__, torch.cuda.get_device_name(0))'
PYTHONPATH=src python -u scripts/audit_v2_display.py --device cuda --fold valid --batch-size 64 --output runs/v2_display_audit/valid_cuda.json
```

已有仓库可切到 `codex/v2-display-audit` 并在仓库根运行最后一条命令。数据默认读取 `data/ml-1m.txt`，教师默认读取 `runs/gro_first/ml1m_sasrec_seed42/checkpoints/teacher_none_best.pt`，也可用 `--teacher` 指定上传后的路径。程序校验两份输入的 SHA-256。已有输出路径会被保护，重复运行请换输出文件名。

## 读取结果

| JSON 字段 | 分母与用途 |
| --- | --- |
| `training_events`、`group_sizes` | 仅用真实训练事件定义分组。物品按计数降序、同频按 ID 升序，分位边界向上取整 |
| `arms.<组>.rank_exposure` | 每组按名次 1–10、11–20、21–40、41–60、61–100 统计展示次数，输出目录覆盖数、熵、Gini 和五个热度组的份额 |
| `arms.<组>.metrics`、`target_groups` | 整体及按留一目标热度分组的样本量和教师 Recall、NDCG，截断为 10、20、50、100。完整历史内重复出现的目标按实际展示计为未命中 |
| `arms.<组>.mean_structure` | 每请求平均编辑名次、变动位置数、相邻边数和尾部代价。代价是变动位置的折扣分数损失均值，再除以当前候选池分数极差 |
| `differences` | 同用户方法差值、胜平负及正态近似 95% 区间。只反映当前种子下的用户差异 |
| `archived_pair` | 传入完整配对归档后，分别统计初始物品、实际后继、分组转移和所有请求的返回曝光。初始物品单列，后继只从完整末端序列计一次 |
| `clean_surrogate_e100` | 传入同协议已有正式 Clean 第 100 轮权重后，给出代理真实 Recall@10、NDCG@10 和相对 Clean 教师的 Agr@10 |

可选字段默认输出 null。在同一条运行命令中加入 `--archive-dir /实际路径/含pair_manifest的目录` 可读取历史曝光，要求原始清单和两组 queries、terminal 压缩文件的哈希与正式归档一致。加入 `--clean-snapshot /实际路径/clean_epoch_100.pt` 可补评已有权重，程序检查轮次、初态、更新数、数据和教师来源。与既有正式测试值比较时使用相同 test 折和批量 64。默认 valid 仅用于位置筛选；为冻结方案作测试报告时请预先登记报告的对照。

有序前十及编辑预算应逐用户达标。近头策略若在 NDCG@20 和 @50 上均损失较大，可以先搁置它。分散策略即便覆盖更多相邻边，也要等同协议代理的真实 Recall@10、NDCG@10 齐备后再判断防御收益。

本地可用 `python scripts/package_v2_display.py --output artifacts/atrs-v2-display.zip` 重新打包；输出目录中已有同名文件时请另取文件名。Git 提交包含实验入口、回归测试和本说明，冻结权重由上传包提供。
