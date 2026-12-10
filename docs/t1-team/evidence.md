# 主结论与证据表

更新：2026-12-10。数值只在注明的数据、指标和比较条件下解释。每个结论应在报告中保留其限制。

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

## 可以形成的研究叙述

有限时间点与无配对使得动态过程难以识别；分群收缩给出一个保守、可解释的方法，并在同源官方对照中获得小幅改善。复杂模型能改进已观察区间的拟合，但未来丰度的连续放大暴露出额外假设风险。当前证据没有测量四份神经候选的 E12.5 准确率。

## 图表入口

- [历史模型独立复核](../../analysis/independent_review_20261126/audit_figure.png)
- [速度与方向诊断](../../analysis/independent_review_20261126/speed_direction_diagnostic/diagnostic_results.png)
- [两步训练的收益与代价](../../analysis/independent_review_20261126/two_step_rollout_v2/rollout_comparison.png)
- 官方配对表直接取 [comparison.json](../../experiments/t1-e125-20261126/official/comparison.json)，可运行 verify_scores.py 核对。

文献与外部数据的说明应按实际使用情况逐项核实。正式 damped_group 只读取三个官方阶段；不能据此把整个历史项目写成“从未使用外部数据”。
