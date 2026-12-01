# 05 实验设计与配置

[研究概览](00_OVERVIEW.md)

## 当前设置与后续覆盖

| 维度 | 设置 |
| --- | --- |
| 数据 | ML-1M、Beauty、Steam |
| 模型 | SASRec、NARM 已接入，BERT4Rec 待扩展 |
| 模型关系 | Identical Model Architecture，同一个 cell 的 Target 与 Surrogate 使用相同架构和容量 |
| 威胁模型 | Data-free Ranking-only Black-box |
| 攻击 | Random、DFME、BECOME |
| 防御 | None、GRO、Ours |
| API | Ordered Top-100 Item IDs |
| 评价 | Full Ranking，Leave-one-out |
| 主指标 | Target Recall@10、Target NDCG@10、Surrogate Recall@10、Surrogate NDCG@10、Surrogate Agreement@10 |
| Agreement 参照 | 同一 seed 的原始未保护 clean Target |
| 随机性 | 当前探索仅 seed 42；方案完成后再考虑 42、43、44 多种子复测 |

首批执行 ML-1M + SASRec，第二个骨干为 ML-1M + NARM，均用 seed 42。Sim4Rec 和异构提取留待扩展。Reverse、Random Shuffle 与 continued-clean 的旧控制保留在历史实验中。攻击策略作为各自独立的防御压力测试，逐个比较同一攻击在 None、GRO、Ours 下的表现。

## 正式矩阵和当前可运行部分

ML-1M + SASRec、seed 42 已完成 None/GRO 下的 Random、DFME 和 BECOME，以及 DFME 的三组随机替换位置对照。A 首轮沿用 `split` 的替换位置和预算，已接入正式 A × DFME。防御方内部代理的预热查询独立记账。[近期研究计划](07_RESEARCH_PLAN.md)

| Attack | None | GRO | Ours |
| --- | --- | --- | --- |
| Random | 正式入口已实现 | 正式入口已实现 | 方法与入口 TBD |
| DFME | 正式入口已实现 | 正式入口已实现 | A、B、A+B 已接入同一 10 项编辑预算的正式入口 |
| BECOME | 论文参数与已记录源码冲突的重建入口 | 同一攻击配置 | 方法与入口 TBD |

用同一攻击下的 GRO 和 None 配对量化防御变化，并同时报告教师的实际推荐效用与代理指标。Clean 教师作为 GRO 的共同起点和主 Agreement 参照。

### NARM 的 GRO 迁移实验

NARM 用单层 GRU 表示前缀，通过全局末状态、局部注意力和双线性物品打分预测下一项。在 ATRS 的滑窗训练中，每窗每轮抽取一个前缀，用真实下一项和负样本做 BCE。隐藏宽度 64，窗口上限 200，embedding dropout 0.25。这里迁移的是 NARM 架构和 GRO 训练步骤，训练设置与原 NARM 会话推荐基准有差别。[NARM 原论文](https://arxiv.org/abs/1711.04725) · [正式配置](../configs/gro_narm_100/ml1m_narm_seed42.json)

先由头训练 NARM Clean，再从其 best 权重做 GRO 微调，两阶段各最多 1,000 轮，用 valid NDCG@10 连续 30 轮无提升早停。两位教师和所有内外部代理均采用 NARM。随后依次跑 Random、DFME、BECOME，每种方法在 None 和 GRO 上使用同配置。Random 和 DFME 各 100 轮，每 20 轮按合成验证选 best，BECOME 沿用 190 轮分阶段日程。采用历史 `unified-defense-v1` 的全物品评测，Agr@10 统一对 NARM Clean。每完成一对就归档其指标，三对齐全后生成完整包。[正式入口](../scripts/run_narm_gro.sh)

## 数据和训练权限

每用户的最后一项作 test，倒数第二项作 valid，其他事件作 train。Teacher 可以用自有 train 训练、valid 选 best。攻击者仅知道公开物品目录、返回的有序 ID 和自己的合成前缀。

外部 Surrogate 训练、超参数选择、早停和阶段反馈均不得使用真实 train/valid/test 标签、真实人气、目标 logits、梯度或参数。BECOME 的反馈只用合成终端前缀的排序一致性。同一攻击跨防御使用同一套训练与选权重规则。目标的真实 test 只在冻结模型后的独立最终评价读取。

防御方内部 Student 与攻击 Surrogate 独立初始化。A 的 train-only 参考数据只属于防御端。历史 T1/T5 的真实 valid 分析属于机制诊断，产物带诊断标记，不能回流正式攻击的配置选择。

## Full Ranking 候选和指标

`display_utility_v1` 单独评测教师实际展示。接口按完整请求历史屏蔽物品，再按分数生成 Clean Top-200，教师输入仍按模型长度截断。四组共享展示口径，编辑条件各改十项并保持有序前十。评测在返回列表上计算 Recall@10、NDCG@10 和 NDCG@50，不把重复的留出目标放回候选。尾部约束以匹配的随机 `split` 候选代价为上限，A、B 分数先在原八个候选中分别归一化，再从可行候选中选择。[展示研究设计](11_DISPLAY_STUDIES.md)

候选宇宙为物品 ID 1..N，0 为 padding。BERT4Rec 的 mask ID 为 N+1，须在实现时排除。用完整训练历史加 valid 项预测 test，先标记历史物品为不可推荐，再恢复重复的真实目标。比较模型使用同一候选 mask，分数降序，平分按 item ID 升序。Source API 的合成序列生成保留历史重复候选，其差异不用于改变两种攻击的生成逻辑。

每用户只有一个真实下一物品，Recall@10 等于该目标是否进入前十，NDCG@10 为命中时的倒数对数折扣。Agreement@10 是 Surrogate 与 clean Target Top-10 的集合交集除以有效候选数 min(10, 候选数)。正式数据的有效候选数均远大于 10。代码保留 hr@10 与 agr@1 兼容字段，主表只展示已冻结的五项。

GRO 属于训练时防御，其 Target 效用来自实际部署的 GRO teacher。未来推理时 Ours 必须通过 evaluator 的 ranking_api 接口计算 Target Utility，直接使用实际返回的保护列表。该接口拿到全部合法目录生成的 Top-100 输出后，依照共同的历史 mask 选出可展示的前十，候选不足时以实际返回结果计分。评价端不从隐藏 clean 分数补入物品。请求端不会收到真实目标标签。对 protected API 的 Agreement 可作内部诊断，主 Agreement 始终指向 clean teacher。

## 预算和公平性

正式采用 BECOME Table 3 的 1k 名义序列预算，三种攻击都初始化 1000 条合成序列。保留各自的生成、蒸馏和方法特定训练参数。取消旧 20k 新前缀硬上限，真实查询消耗单独记录。BECOME 有选择性延长与反馈，同一名义序列数并不确保实际请求相等。统计定义见 [数据集与预处理](04_DATA.md)。

同一种攻击跨防御的 nominal M、生成长度、采样策略、margin、优化器、学习率、训练 schedule 和种子映射完全一致。GRO 与未来 Ours 训练时防御从同一 clean best 出发，记录 parent SHA 和训练步数。不同攻击允许采用原有的不同损失和训练 schedule，论文按攻击分别分析防御收益。

<a id="configuration"></a>

## 论文配置与实现来源

核查对象为本地 DFME 论文 §5.1 / Table 3 和 BECOME 论文 §5.1 / Table 2、Table 3。已逐页检查 DFME PDF 第 9 页和 BECOME PDF 第 7 页的表格与段落。官方 Git 快照 HEAD 亦与本地固定版本一致。

| 来源 | 固定版本与入口 |
| --- | --- |
| DFME | 47f841b708eb25d3aa996aefcbdfba6b713741b3，utils.py、distill.py、trainer/distiller.py、datasets |
| BECOME | 83355ef723e16ca826d013c23938f51f0e0b453e，相同子模块及 trainer/utils.py 的 random_len |
| GRO | 论文 Eq. (4)–(6)，BERT4Rec 设置；当前代码为独立 SASRec 迁移实现，官方源码等价性 TBD |
| ATRS 历史配置 | configs/phase1/ml1m_sasrec_seed42.json，保留以供追溯 |
| ATRS 正式配置 | configs/formal/ml1m_sasrec_seed42.json、seed43.json、seed44.json |
| 当前已训练教师的配置 | configs/gro_first/ml1m_sasrec_seed42.json |
| 当前代理配置 | configs/gro_400/ml1m_sasrec_seed42.json，复用已有教师，Random/DFME 各 400 轮，BECOME 沿用阶段设置 |
| 下轮合成验证配置 | configs/gro_100/ml1m_sasrec_seed42.json，Random/DFME 各 100 轮，每 20 轮验证并保留最佳权重 |

来源链接为 [DFME 论文](https://arxiv.org/abs/2109.01165)、[DFME 固定代码](https://github.com/Yueeeeeeee/RecSys-Extraction-Attack/tree/47f841b708eb25d3aa996aefcbdfba6b713741b3)、[BECOME 论文](https://doi.org/10.1145/3746252.3761032)、[BECOME 固定代码](https://github.com/Loche2/BECOME/tree/83355ef723e16ca826d013c23938f51f0e0b453e)、[GRO 论文](https://arxiv.org/abs/2310.16335)。

### 论文已经确认的配置

下表按 ML-1M、Steam、Beauty 排列，避免 BECOME 文本的 ML-1M、Beauty、Steam 顺序导致转录错误。

| 参数 | ML-1M | Steam | Beauty | 依据 |
| --- | ---: | ---: | ---: | --- |
| 模型与合成序列长度 | 200 | 50 | 50 | DFME §5.1.3；BECOME §5.1.5 |
| Dropout | 0.1 | 0.2 | 0.5 | DFME Table 3；BECOME §5.1.5 |
| BERT4Rec mask probability | 0.2 | 0.2 | 0.6 | DFME Table 3；BECOME Table 2 |
| Ranking margin | 0.75 | 0.5 | 0.5 | 两篇配置表 |
| Negative margin | 1.5 | 1.0 | 0.5 | 两篇配置表 |
| SASRec / BERT4Rec layers | 2 | 2 | 2 | 两篇配置表 |
| SASRec / BERT4Rec heads | 2 | 2 | 2 | 两篇配置表 |
| Optimizer | Adam | Adam | Adam | 两篇 §5.1 |
| Learning rate | 0.001 | 0.001 | 0.001 | 两篇 §5.1 |
| Weight decay | 0.01 | 0.01 | 0.01 | 两篇 §5.1 |
| Batch size | 128 | 128 | 128 | 两篇 §5.1 |
| DFME linear warmup | 100 steps | 100 steps | 100 steps | DFME §5.1.3 |

BECOME 未明确 warmup。其 §5.1.5 给出 rho_init=0.1、N=8、Gamma=0.5、alpha=0.8、beta=0.5。DFME Table 4 主实验采用 5k 序列，BECOME Table 3 在相同架构和 B=1k 下比较 Random、DFME、BECOME。统一防御协议采用后者的 1k 名义序列数。

### 论文、官方代码与正式配置差异

| 项目 | 原论文 | 作者固定代码 / ATRS 历史实现 | 正式处理与状态 |
| --- | --- | --- | --- |
| ML-1M length | 200 | DFME 200，BECOME 400，ATRS 400 | 已修改正式模型长度为 200，生成长度 200 |
| Steam / Beauty length | 50 / 50 | DFME 50/50，BECOME 100/100 | 已确认论文值，正式扩展入口 TBD |
| Steam mask probability | 0.2 | 两仓库 utils.py 为 0.4 | 已确认冲突，最终 Setting 按论文 0.2，BERT 实现 TBD |
| 优化器 | Adam | 两仓库 set_template 为 AdamW，ATRS AdamW | 已修改正式入口为 Adam，保留旧 AdamW |
| DFME warmup | 100 | set_template 与 distill.py 关闭 warmup | 正式开启 100-step linear warmup；后续 linear decay 依据原 scheduler 函数 |
| BECOME warmup/scheduler | 未明确 | warmup 关闭，StepLR gamma=1，相当于恒定 LR | 正式保留恒定 LR 和 0 warmup，注明源码依据 |
| ML-1M DFME margins | 0.75/1.5 | 原函数默认 0.5/0.5，ATRS 同默认 | 已修改正式 DFME 为论文值 |
| API / evaluation | Top-100，DFME 明确 sampled 101 | 旧 ATRS 同时输出 full/sample | 按冻结协议只在正式表输出 Full Ranking |
| Agreement 参照 | 作者模型与对应 Target | 旧 GRO cell 参照 GRO teacher | 已修改正式主 Agreement 统一参照 clean Target |
| nominal budget | DFME 5k，BECOME 1k | 上游交互输入 M，ATRS 100/166 条且 20k cap | 已修改正式全部 M=1000，取消旧硬 cap，分开报告真实账本 |
| BECOME rho / phases | 0.1 / 8 | 源码 initial+8=9 轮，ATRS 0.2+4 phase | 已修改正式 initial+8，rho=0.1 |
| BECOME alpha / beta | 0.8 / 0.5 | 源码硬编码 0.75 / 1，ATRS 0.5 / 0.5 | 正式采用论文 0.8/0.5，差异保留在配置与报告 |
| BECOME 频次 | 统计响应列表全部物品，Eq.16 | 源码只累计被选物品；旧 ATRS 在抽样事件更新列表 | 正式按新响应累计全列表，包括终端，缓存响应避免重复累加 |
| BECOME 采样概率 | Eq.17–18 正随机排名权重与逆频次的加权采样 | 源码两次 softmax，硬编码 alpha | 正式按论文直接正权重归一化抽样；源码精确输出一致性 TBD |
| BECOME phase 正态分布 | 给公式，未给 mu/sigma | random_len 默认 N(0,1)，abs/round 后分配 | 正式使用 0/1 和 round，总增量守恒；旧实现 1/0.2 与 floor 保留为默认旧路径 |
| BECOME 反馈 | Eq.8 未唯一明确 D | 源码 synthetic terminal Agr@10，旧 ATRS Top-100 | 正式改为 Top-10，反馈经过同一个 ranking oracle |
| BECOME 选择范围 | Eq.9 对序列集合排序 | 源码每生成批内筛选，旧 ATRS 全局 | 当前全局低一致性选择遵循论文描述，源码批内完全等价性 TBD |
| BECOME training | 先初始，再阶段生成/蒸馏 | 源码每轮 20，最后 30 epochs | 正式 8 次追加阶段、每阶段 20、最后 30，初始阶段 20 |
| BECOME synthetic holdout | 阶段反馈用合成数据 | 原 loader 终端作 valid，旧 ATRS 终端也进训练 | 已修改正式终端作为该阶段 holdout，只在成为非终端后进入训练 |
| DFME / BECOME negative sampler | 负样本目标的论文描述 | 源码 Top-K 权重置零再 softmax，有放回；Top-K/pad 仍有正概率 | 正式显式 source_softmax 复现作者分布，旧严格 outside_topk 入口保留 |
| BECOME negative 数量 | Eq.22 的 j 规则与候选池存在歧义 | 源码每正例 30 个；旧 ATRS 用 catalog 推导 j | 正式固定 30 取自源码，paper-native j 的解释 TBD |
| GRO student loss 尺度 | Eq.4 两项求和 | 旧 ATRS 分别 mean | 已修改正式为 item-sum 后 batch-mean，旧 mean 入口保留 |

以上选择形成论文参数优先、未公开项追溯源码/已有配置的重建方案。每一攻击的生成和损失机制独立，同一攻击跨防御使用同一套设置。对冲突项的固定选择不构成与作者源码逐值等价的声明。

### 未完整公开参数的来源

| 参数 | 当前执行值 | 来源和验证边界 |
| --- | --- | --- |
| Embedding dimension | 64 | 两官方 utils.py set_template，当前 SASRec 配置 |
| Teacher 最大 epochs | 1000 | 两官方 set_template，沿用现有值 |
| Teacher patience | 30 | 现有 ATRS 配置，论文与官方训练循环未给相同 early stopping |
| GRO 追加 epochs | 最多 1000，patience=30 | 原论文继续训练至收敛，1000 为本项目上限 |
| GRO 追加训练 scheduler / warmup | constant / 0 | 现有 ATRS 追加训练行为，在正式 JSON 单独显式记录 |
| Random / DFME Surrogate epochs | 100 | 采用 `gro_100` 和 `gro_narm_100` 的预算。历史 `gro_400` 与 `gro_first` 分别为 400 轮和 1,000 轮 |
| Surrogate checkpoint | gro_400 用 400 轮末权重，gro_100 用 100 轮内五个验证点中的最佳权重 | 真实 test 在选定权重后用于最终评价 |
| GRO rank/negative/swap margin | 0.5/0.5/0.5 | 现有 ATRS，GRO 原始超参数精确对应 TBD |
| GRO swap_weight | 0.01 | 现有 ATRS，保持可追溯工程选择 |
| Sliding fraction | 0.5 | 官方 utils.py，窗口边界与上游存在细节差异 |
| norm/bias weight decay 分组、Adam eps | 分组无衰减，eps=1e-8 | 沿用当前实现，两源码的 Adam/AdamW 分支也有分组和 eps 差异 |
| 种子 | 当前仅 42；43、44 保留 | 项目执行编号；探索阶段单种子，多种子复测延后 |
| Ours 机制与参数 | TBD | 等待研究证据，当前不生成 Ours 指标 |

旧 configs/formal 的 20-epoch 方案保留供追溯。当前 gro_first 的训练轮次独立记录在 configuration_sources，同一攻击跨未来防御条件保持这一轮次规则。真实 test 数值不作为调参依据。

### 当前代码映射

| 功能 | 入口 |
| --- | --- |
| 读取配置、教师、攻击与独立最终评价 | [cli.py](../src/atrs/cli.py) 的 _configuration、_fit_teacher、_run_attack |
| 各自生成 / 蒸馏 | [attacks.py](../src/atrs/attacks.py) 的 generate_random、generate_dfme、generate_become、pairwise_loss |
| 优化器与 warmup 接续 | [training.py](../src/atrs/training.py) 的 source_optimizer、linear_warmup_decay、save_checkpoint |
| 主指标 / 保护输出效用 | [evaluation.py](../src/atrs/evaluation.py) 的 evaluate、ranking_api 参数 |
| GRO Eq.4–6 | [gro.py](../src/atrs/gro.py) 的 gro_step 和 loss_normalization |
| 正式资源计数 | [api.py](../src/atrs/api.py) 的 QueryCounts、RankingOracle |
| 正式完整运行 / 聚合 | [run_formal.py](../scripts/run_formal.py)、[export_results.py](../scripts/export_results.py) |

教师按真实验证集 NDCG@10 早停。gro_100 用已查询的合成序列终端验证。候选集是目标返回的 Top-100，目标排第一的物品作为相关项。Random、DFME 每 20 轮计算 R@10 和 NDCG@10，以 NDCG@10 选最佳权重。BECOME 每阶段末显示同样的合成验证指标，训练与反馈规则沿用原配置。真实测试集采用 Full Ranking。结果 JSON 记录最佳轮次、实际训练轮次和轮次上限。同一种代理跨防御使用同一配置，100 轮与 400 轮分开记录，因为预算、学习率计划和选权重规则不同。
