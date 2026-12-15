# 汇报图及其口径

[回到讲述顺序](../research-20261215.md) · [新研究的完整说明](../../../analysis/t1_joint_20261215/README.md)

建议主讲只选 4 到 6 张图，其他放答疑。前五张图的负值表示误差降低。较早的图中有些坐标轴是相对**降幅**，符号相反，应以每张图的标注为准。

| 图 | 建议用途 | 说明 |
|---|---|---|
| [三种误差](01_tradeoffs.png) | 主结果 | 同一套 E9.5 候选，按批先算相对随机复制的变化，各列刻度不同 |
| [来源上限](02_capacity.png) | 解释名额和不放回约束 | 早期 12 群中的第 0 群，目标折算仅用于说明困难 |
| [45 套分群](03_boundaries.png) | 稳健性 | 所有点来自同一历史目标，分组边界只用于评价 |
| [唯一反例](04_exception.png) | 误差解释 | 重划分 4 的 8 群边界，展示平均 MSE 加法分解，单位为百万分之一 |
| [五套划分](05_splits.png) | 代价披露 | 条形范围为 12 批的最小与最大值 |
| [分期迁移](clock_01_auc.png) | 研究起点 | 早期 AUC、下一段迁移及目标重拟合阳性对照有不同信息边界 |
| [选样代价](clock_02_cost.png) | 行选择研究 | 衡量早期 PCA20 中的误差，不能与全基因的数字相加 |
| [来源限制](clock_04_capacity.png) | 早期选样对照 | 早期学习的聚类不等于细胞谱系 |
| [旧步长试验](early_02_step.png) | 比较 0.25 和 0.50 | 早期另一个全样本研究的固定来源 |
| [旧分群敏感性](early_05_partition.png) | 检查评价选择 | 9 套边界和新研究的 45 套边界问题不同 |
| [官方配对分差](early_06_official.png) | E12.5 独立证据 | 四项为加权贡献，原始值见[官方记录](../../../experiments/t1-e125-20261126/official/comparison.json) |
| [旧方向试验](early_07_direction.png) | 为什么配平实际增益 | 步长相同不保证表达改动相同 |

已提交 PNG 供直接引用。用科研环境在仓库根目录生成高分辨率 PNG 和矢量 SVG，无需原始数据。前缀 `early_` 和 `clock_` 对应下列各自输出目录中的同名图。

```bash
python -B analysis/t1_readiness_20261215/figures.py --output ../t1-images/early
python -B analysis/t1_clock_transfer_20261215/figures.py --output ../t1-images/clock
python -B analysis/t1_joint_20261215/figures.py --output ../t1-images/joint
```

图表使用官方授权数据的聚合统计。请保留任务、评价阶段、比较方法和指标方向。引用时注明 Virtual Embryo Challenge 数据来源及本组分析，另在报告中披露 Codex 的辅助范围。
