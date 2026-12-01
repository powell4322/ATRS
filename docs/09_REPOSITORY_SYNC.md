# 09 仓库同步与产物管理

[研究概览](00_OVERVIEW.md) · [环境与运行命令](08_COMMANDS.md)

## Git 和共享账号

Git 按平时的方式在本地提交。矩池云上用自己的实例和项目目录克隆代码，跑完后把结果包直接下载到本地。需要把结果纳入仓库时，在本地解包、核对并提交指标 JSON、配置与 manifest。

`data/ml-1m.txt` 已在 GitHub `main`，本地文件与远端一致，克隆项目时自动取得。

<a id="teacher-transfer"></a>

## 教师权重来源

Clean/GRO 教师来自 `581e86c`，已验证可在 `846ee22` 用原配置复用。四个 checkpoint 已一次性发布为 GitHub Release 附件。运行命令会从 Release 取得 ZIP，在项目根目录解包到 `runs/gro_first/ml1m_sasrec_seed42/checkpoints/`。两个 `best` 用于评估，两个 `latest` 供启动器识别早停状态。日常 Git 继续忽略 `runs/` 和模型权重。[GitHub 教师权重发布页](https://github.com/powell4322/ATRS/releases/tag/checkpoints-ml1m-sasrec-seed42)

离线 Git bundle 含代码和 ML-1M 数据。现有 ZIP 仅为 SASRec 教师，NARM 使用 [正式配置](../configs/gro_narm_100/ml1m_narm_seed42.json) 在实例上训练自己的教师。

[过夜入口](../scripts/run_overnight.sh)分别为展示配对、满足条件时的四格和 NARM 生成产物。NARM 每完成同方法的 None/GRO 两格就更新 `result/gro_narm_100/SUMMARY.md`，六格完成后再生成 `gro-ml1m-narm-seed42-e100-metrics.tar.gz` 和 `gro-ml1m-narm-seed42-e100-full.tar.gz`。轻量包用于同步指标，完整包含教师、代理、查询记录及日志，下载到本地备份。核对下载后，再结束自己租用的实例。
