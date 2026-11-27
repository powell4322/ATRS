# ATRS 序列推荐模型提取防御研究

我们在自有序列推荐模型和公开数据集上研究 Top-K 排序保护，重点分析排序监督和查询反馈如何影响代理学习。

[研究概览](docs/00_OVERVIEW.md)汇总研究问题与全部文档。当前使用 ML-1M、SASRec、seed 42。Clean 和 GRO 教师已完成训练，下一次在矩池云复用这组教师，一次跑完 GRO 下的 Random、DFME 和 BECOME，然后下载结果。

- [研究思路与机制](docs/01_RESEARCH_IDEAS.md)与[实验设计与配置](docs/05_EXPERIMENT_DESIGN.md)
- [实验结果与机制分析](docs/06_RESULTS.md)与[近期研究计划](docs/07_RESEARCH_PLAN.md)
- [环境与运行命令](docs/08_COMMANDS.md)与[仓库同步与产物管理](docs/09_REPOSITORY_SYNC.md)
