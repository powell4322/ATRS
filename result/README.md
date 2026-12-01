# 实验结果归档

每次完整运行后，将验证过的任务指标 JSON、配置副本和 `manifest.json` 放在 `result/<profile>/<实验>/`。正式配置的自动汇总为 `result/<profile>/SUMMARY.md`，可从归档重新生成。研究者记录的现象和解释见 [实验结果与机制分析](../docs/06_RESULTS.md)。

## 当前结果索引

| 阶段 | 已归档内容 |
| --- | --- |
| SASRec None/GRO 基线 | Random、DFME、BECOME 各一对，共六组。本地归档 `result/gro_100/`。 |
| DFME 随机替换 | 同一 10 项预算下的双区间、前区间、后区间。本地归档 `result/random_tail_bands_*/`。 |
| A 的配对短测 | 本地 CPU 已完成。归档 `result/a_split_probe/ml1m_sasrec_seed42_cpu/result.json`。 |
| A、B、A+B × DFME | 三组已校验。本地归档 `result/a_dfme_100/`、`result/b_dfme_100/`、`result/a_plus_b_dfme_100/`。[同预算对照](../docs/06_RESULTS.md#ablation-dfme) |
| 展示接口对照 | Clean、随机 `split`、A+B 和约束 A+B 的逐用户检查与 NDCG@50。[结果表](display_utility_v1/ml1m_sasrec_seed42/SUMMARY.md) · [原始 JSON](display_utility_v1/ml1m_sasrec_seed42/result.json) |
| NARM None/GRO 基线 | 本地六格冒烟通过。正式运行产物写入 `result/gro_narm_100/`，结果待测。 |

`snapshots/` 保存带状态标记的轻量历史记录。2026-11-21 快照含已早停的 Clean/GRO 教师验证指标与 Random 前 77 轮日志摘要。正式结果使用独立 test 指标。

完整 checkpoint、查询和日志保存在 `runs/`，需要复用或复评时备份到持久存储。每个任务的轻量归档可以单独同步。[仓库同步与产物管理](../docs/09_REPOSITORY_SYNC.md)
