# 主结论与证据表

更新于 2026-12-15。数值只在注明的数据、指标和比较条件下解释。每个结论应在报告中保留其限制。

| 编号 | 结论与数值 | 证据 | 适用边界 |
|---|---|---|---|
| E1 | 三阶段细胞数 16,787 / 17,057 / 24,979；32,285 基因；log1p(CP10K) | [数据检查](../../analysis/independent_review_20261126/data_inspection.json) | 无逐细胞配对，原文件没有可供划分的胚胎/批次 ID |
| E2 | 同一 R40 源池，R40 总体方向余弦 0.26279，高于模块的 0.18666；历史群内 RMSE 0.071375，高于模块的 0.070162 | [独立重算报告](../../analysis/independent_review_20261126/review_report.txt) | 这是指定分群及目标权重下的 E10.5 回顾性本地评价；换权重可能改变排序 |
| E3 | damped_group 对同源 CopyLast：官方总分 68.7773→69.5202，增量 0.7429，四项均提高 | [评分与文件哈希](../../experiments/t1-e125-20261126/official/README.md) | 一个隐藏 E12.5 目标；自动成绩不是最终奖项；不把全部超过 50 的优势归给修正 |
| E4 | 单步→两步训练：已观察两日过程 MMD² 0.012458→0.006702，协方差误差 0.331216→0.270346 | [两步报告](../../analysis/independent_review_20261126/two_step_rollout_v2/report.txt) | E10.5 参与拟合，仅为留出细胞评价；早期单日目标恶化 6.7%，晚期群内 RMSE 恶化 0.25% |
| E5 | 未来压力检查中，两步组来源 ESS 均值 351→320，预定稳定性门槛未通过 | [判据结果](../../analysis/independent_review_20261126/two_step_rollout_v2/decision.json) | 没有未来真值，不能解释为准确率下降的测量值 |
| E6 | 全量两步延续版精确加权分布中，一个来源簇从 15.7%→约93.4%；成品矩阵约93.1%行来自该簇 | [来源审计](../../analysis/independent_review_20261126/two_step_rollout_v2/composition_audit.json) | 来源标签不是未来真实细胞类型；加权池和整数抽样成品分开报告 |
| E7 | 固定表达，仅停止第二天丰度累积，两个全量种子平均 ESS 328.1→613.7 | [机制诊断](../../analysis/independent_review_20261126/two_step_rollout_v2/mass_diagnostic.json) | 事后诊断，变化由约束构造产生；不证明未来准确率改善 |
| E8 | 四组组件诊断：群级交叉校正相对共同系数，群内 RMSE 平均配对相对下降 0.4436%（6/6 改善）；相对未校正群系数反而上升 0.0472%（0/6 改善） | [全部结果](../../analysis/report_preparation_20261210/damped_component_ablation/run_002/report.md)、[运行前方案](../../analysis/report_preparation_20261210/damped_component_ablation/protocol.md) | E10.5 一半校准另一半评价；2 折 × 3 源池不是 6 个独立时间点。交叉校正改善方向/MMD²，却未降低群内误差；协方差误差略高于 CopyLast 与共同系数 |
| E9 | 0.25 步相对同源复制，群内 R 平均降 0.1483%，12 批改善。0.50 步反而高 1.2038% | [早期两阶段结果](../../analysis/t1_readiness_20261215/run_002/results.json) | 目标加权，12 个源池共用 E10.5。0.50 步的总体方向、分布指标仍可更好 |
| E10 | 两千行时小步的期望 MSE 降幅中 57.63% 来自抽样项。换评价分群，目标加权下两套翻转 | [敏感性检查](../../analysis/t1_readiness_20261215/run_002/sensitivity.json) | 条件于分群、预测与目标文件，不是官方分差的分解。等群下 9/9 支持小步 |
| E11 | 各群方向相对固定组成的共同方向，同步长时群内 R 高 0.0897%，配平后低 0.1216% | [方向对照](../../analysis/t1_readiness_20261215/run_002/direction_results.json) | 追加对照。包含组成变化的总体方向在群内误差上又优于各群方向，协方差误差较高 |
| E12 | 同一分期分类器早期 AUC 0.9944，下一段 0.4413。固定各群入选人数重抽仍保留 88.2% 的分布距离改善 | [分期与迁移](../../analysis/t1_clock_transfer_20261215/README.md) | 单个时间段，不能据此反转分数。重抽为条件期望 |
| E13 | 强选加前推的主划分全基因 MMD² 比随机复制低 9.69%，协方差误差高 7.82%。强选 60 批中 32 批缺群 | [交叉对照](../../analysis/t1_joint_20261215/run_001/summary.json) | 配对共用候选，涉及缺群的完整群内 RMSE 不定义 |
| E14 | 同预算下，原样 risk 对 limited 的主划分群内 RMSE 低 1.69%，MMD² 低 10.13%，协方差误差低 2.68% | [分配计划](../../analysis/t1_joint_20261215/allocation_plan.md)和[判据](../../analysis/t1_joint_20261215/run_001/allocation_summary.json) | 含方差与只用频率相比，原群内指标仅 3/5 更低 |
| E15 | risk_step 对 copy 的主划分全基因 MMD² 低 15.12%，群内 RMSE 低 0.91%。重划分 4 协方差误差高 0.37% | [逐对比较](../../analysis/t1_joint_20261215/run_001/paired.csv) | 属于 E10.5 回顾。与旧官方预测无对应分数 |
| E16 | 另学 45 套评价分群，原样 risk 对 limited 有 45 套群内改善，对 copy 有 44 套 | [变换边界](../../analysis/t1_joint_20261215/run_001/boundary_summary.json)和[反例](../../analysis/t1_joint_20261215/run_001/exceptions.json) | 同批预测重复评价。主问题达标，仍可能存在系统偏离 |
| E17 | 只换群配比并保留群内所有候选，risk 对 limited 的全基因分布和协方差损失同向下降 5/5 | [混合分解](../../analysis/t1_joint_20261215/run_001/mixture_summary.json) | 使用真实目标权重的事后诊断，核含对角，协方差误差取平方 |
| E18 | 在分配系数中去掉跨行同基因对应，全基因距离收益仅保留 17.7%–23.0%，协方差收益保留 16.9%–23.1% | [行摘要方案](../../analysis/t1_joint_20261215/profile_plan.md)和[完整结果](../../analysis/t1_joint_20261215/run_001/profile_summary.json) | 相对 equal_var 的额外降幅之比。仅考察配额系数，分群未打乱 |

## 可以形成的研究叙述

有限时间点下，选多少细胞和怎样改写表达会影响不同的误差。可先讲[名额分配与反例](research-20261215.md)，再讨论正式分群收缩与同源复制的官方比较。神经模型的来源集中作为另一个外推风险。新选样方法和四份神经候选均无 E12.5 准确率证据。

## 图表入口

- [新图和历史图的使用说明](figures-20261215/README.md)

- [历史模型独立复核](../../analysis/independent_review_20261126/audit_figure.png)
- [速度与方向诊断](../../analysis/independent_review_20261126/speed_direction_diagnostic/diagnostic_results.png)
- [两步训练的收益与代价](../../analysis/independent_review_20261126/two_step_rollout_v2/rollout_comparison.png)
- 官方配对表直接取 [comparison.json](../../experiments/t1-e125-20261126/official/comparison.json)，可运行 verify_scores.py 核对。

文献与外部数据的说明应按实际使用情况逐项核实。正式 damped_group 只读取三个官方阶段；不能据此把整个历史项目写成“从未使用外部数据”。
