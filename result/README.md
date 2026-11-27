# 实验结果归档

每次完整运行后，将验证过的任务指标 JSON、配置副本和 `manifest.json` 放在 `result/<profile>/<实验>/`。正式配置的自动汇总为 `result/<profile>/SUMMARY.md`，可从归档重新生成。研究者记录的现象和解释见 [实验结果与机制分析](../docs/06_RESULTS.md)。

`snapshots/` 保存带状态标记的轻量历史记录。2026-11-21 快照含已早停的 Clean/GRO 教师验证指标与 Random 前 77 轮日志摘要。正式结果使用独立 test 指标。

完整 checkpoint、查询和日志保存在 `runs/`，需要复用或复评时备份到持久存储。每个任务的轻量归档可以单独同步。[仓库同步与产物管理](../docs/09_REPOSITORY_SYNC.md)
