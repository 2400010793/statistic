# T1 期末汇报的实验依据

[汇报文件与讲稿](../../docs/t1-team/final-20261222/README.md) · [正式测试回执](../../experiments/t1-e125-20261126/official/README.md) · [正式模型代码](../../experiments/t1-e125-20261126/reproduce_damped_group.py)

## 按幻灯片查数

| 页码 | 可以复核的问题 | 数据与代码 |
| --- | --- | --- |
| 2–4、6、9–11、21 | 过滤稀疏矩阵中的显式零后，每期平均检出多少基因？两条示例怎样从群均值走到单细胞表达？ | [演算数值](examples.json) · [逐行复算](trace_examples.py) |
| 5、18 | 维数和聚类数对结果的影响是否一致？ | [30 组回测及图表](grid/README.md) · [逐批误差](grid/errors_by_draw.csv) · [筛选条件](grid/design.md) |
| 7、8、19 | 位移拟合、解码和迁移分别有哪些证据？ | [神经 OT 实验](https://github.com/2400010793/statistic/tree/df3f2bce05dc58f3b2b03d710ac1ad2ec54b18ba/experiments/t1-ot-history) · [分期分类器](../t1_clock_transfer_20261215/README.md) |
| 12–14 | 四个分项怎样合成总分？ | [回执与贡献](receipts.json) · [官方结果核算脚本](../../experiments/t1-e125-20261126/official/verify_scores.py) |
| 15 | 外部 E18.5 上提升来自哪项？ | [逐批四项得分](grid/external_scores.csv) · [外部数据与代码](https://github.com/2400010793/statistic/tree/fcd39e2700e7f0134dbc37341dae81434dbdda85/experiments/t1-gse193346) |
| 16 | 第 17 群借用相近群的变化后怎样？ | [细群与父群](hierarchy/README.md) · [逐群误差](hierarchy/group_means.csv) |
| 20 | 同一批参考行和重新分配名额的复制有何差别？ | [校准和复核](calibration/README.md) · [检出与分群对照](https://github.com/2400010793/statistic/tree/5e0dc6d7cfab74a2f74a14977a7b18010f567f5a/analysis/t1_detection_20261220) |

补充讨论见[趋势能延续多久](trend.md)、[12 群逐群系数对照](historical-alpha.csv)和[收缩系数敏感性](https://github.com/2400010793/statistic/tree/fd153af11152f0da4d62a2f34e6c48c81d4d6708/analysis/t1_alpha_20261222)。E10.5 事后估计与 E12.5 正式系数使用了重叠的历史数据，相关程度不能充当独立预测检验。

## 读表时注意

- 正式的 20 维、12 群对照只检验固定来源细胞后整套群内修正的作用。该组官方得分不能移给本地的 24 群版本。
- 第 5 页色表以 20 维、12 群为基准，按每组 12 批误差均值重算相对差。配套网格图及 summary.csv 的百分比列则以 20 维、24 群为基准。比较时可以直接使用同一张表中的原始误差列。
- E10.5 仅有两个输入期，选参时统一用 0.25 步长。外部三期回测在 GSE193346 中重新拟合。两个窗口均用于方法比较，重复抽样无法替代独立的发育时间窗口。
- 选参用的全基因单核 MMD² 和四项评分中的多核分布得分计算不同。前者越低越好，后者经换算后越高越好。
- 第 16 页的群内均值误差来自全量同群来源与目标。其他全局回测表的 12 批平均不能代替这个数。群号从 0 开始，细胞行号从 1 开始。

## 三种复核方式

以下命令均在仓库根目录运行。

**核对归档与讲稿**。Python 3.11 以上，仅用标准库，离线运行。它会检查正式分数的计算、示例与图表、12 批配对、20 种方法的校准结果、内嵌文件清单和汇报页序。

```bash
python3 -B analysis/t1_final_20261222/verify.py
```

**从逐批记录重建汇总**。安装 NumPy 和 pandas 后，在两个不同的空目录解压 [PCA 网格复现包](grid/replay.zip) 和 [细群复现包](hierarchy/replay.zip)。各自在包根目录执行 `python3 -B summarize.py`。前者把重建表写到 rebuilt，后者写到解压目录。两个包都保留了脚本、逐批记录、说明、文件校验和与评分代码许可。压缩包中的相对路径以各自的 README 为准。

**从三期授权矩阵重建算例**。使用[正式版依赖](../../experiments/t1-e125-20261126/requirements-damped.txt)。将下方目录替换为已有授权数据根目录，包含 raw/T1 和 p3/T1。脚本会检验[输入哈希](../../experiments/t1-e125-20261126/raw_data.sha256)和基因顺序，调用正式模型中的归群、分半估计和校正函数，重算 K12 第 38 行和 K24 第 7 行。不同 BLAS 或软件版本可能改变聚类编号，请先核对依赖。脚本只在内存中构造矩阵，不会下载、上传或提交任何内容。

```bash
python3 -B analysis/t1_final_20261222/trace_examples.py --data-root /path/to/authorized/data
```

本分支仅含汇报、复算用汇总、选取的算例和实验记录。正式测试的 E12.5 真值不可见，复核回执不等于重跑隐藏评分。分群诊断用到的公开外部数据仅用于正式提交后的研究。
