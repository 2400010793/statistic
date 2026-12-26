# 小鼠胚胎心脏单细胞表达分布的时间外推

2026 秋季统计学习课程，Virtual Embryo Challenge T1。黄乐天、张傲林、程禹瑞，队名 Statistic，Human Team。

## 一、没有原始数据时怎样复算

报告中的正式成绩来自 2026 年 11 月 26 日两份服务器回执。其余比较使用 E10.5，分为只用前两期生成预测的历史回测和已经见过部分 E10.5 的同日留出。先看报告第 5 页图 2，可以分清三种比较各自能回答的问题。

解压整个压缩包。在含本文件的 T1_reproduction 目录中使用 Python 3.11 或更新版本，勿启用 -O。下面的核对只使用标准库，不需要联网、账号或额外安装。

```bash
python3 -B verify.py
python3 -B exhibits.py
```

第一条命令核对 SHA256SUMS、正式回执和逐批记录，在 rebuilt/ 中写出 10 份 CSV。最后一行应以 PASS 开头。第二条命令从实验记录生成四幅数据图的 TeX 源文件和附录表 A1 的各行。两条命令都可用 --out 指定输出位置。重复使用同一个目录会更新同名汇总。tables/ 存放同一组参考 CSV，可直接阅读。

下表给出论文与复算输出的对应关系。表中所有路径均从 T1_reproduction 目录起算。

| 论文位置 | 原始依据与代码 | 应看到的结果 |
| --- | --- | --- |
| 表 1、表 2 | analysis/trace/examples.json、trace_examples.py 和 calibration/group_audit.json | 三期合计 58,823 行。第 38 行来自 E10.5 第 7,855 行，所属群的 849 个细胞分得 68 个名额 |
| 第 2.3 节重新归群 | checks/source_reclassification.csv 和 additional.py | 离线只检查人数和收支关系。修正前后各 2,000 行，75 行换群，第 8 群由 372 行变成 348 行。从预测矩阵重算见下文 formal |
| 图 1 和式（2） | analysis/trace/historical-alpha.csv 和 analysis/t1_alpha_20261222/results/lower/full_alpha.csv | 第 2、4、5 群取零，最大系数约为 0.489。full_alpha.csv 的 source_count 是同日检验的 E9.5 行数，正式 E10.5 配额见 examples.json 的 12.quotas |
| 表 3 | experiments/t1-e125-20261126/official/ 中的回执和校验脚本 | official.csv。复制 68.7773，修正 69.5202，相差 0.7429 |
| 表 4、6 和附录表 A1 | calibration/ 下的 main.csv、disjoint.csv、anchors.csv 和 ot_raw.csv | history.csv。逐批重新计算四项及总分，同批复制和目标对照分别为 50、100 |
| 第 3.3、4.2 节首批演算 | calibration/main.csv、anchors.csv | example.csv。重配名额换掉 45 行，得 46.32 分。12 群修正命中 117 个，参考表达排序命中 186 个，差异基因项得 43.00 分 |
| 表 4 和图 3 | calibration/main.csv、disjoint.csv 和 additional.py | composition.csv、paired_draws.csv、paired_summary.csv。主分析中两种配额下的修正分别提分 11/12 批和 4/12 批 |
| 表 5 和图 4 | history/eval/compare24.py 和 calibration/matched24.csv | matched.csv。24 群相对 12 群分别提高 0.731 和 0.722 分 |
| 表 7 | history/eval/research/T1-val.json、calibration/anchors.csv 和 additional.py | anchor_sensitivity.csv。固定公开 P2 参照时，主分析中复制均分 48.915，改进解码 49.974 |
| 表 8 和附录的精度差异 | analysis/t1_alpha_20261222/results/lower/、checks/alternate_lower/ 和 checks/boundary.csv | lower.csv。分半交换后共 40 组，允许负值时整体 RMSE 降幅为 0.0457%。另列一组数值精度对照 |
| 表 9 和图 5 | analysis/t1_alpha_20261222/results/cap/ 下的逐批记录 | limits.csv。80 组中有 69 组验证最优上限不唯一。另 9 批四项评分中，对称 0.5 比非负 0.5 平均低 0.151 分 |

**哪些数字能独立复算。** 服务器在两份回执中分别舍入四项和总分。按 0.25、0.25、0.30、0.20 加权后，脚本允许总分相差 0.0001。离线核对能确认回执算术和已保存的摘要。拥有获准数据后，还能实际重建预测，核对文件身份。两种方式均不提供未公开的 E12.5 实测矩阵。

**为什么两次换算的复制均分不同。** 每批取 1,706 行 E9.5 作为 R，另取互不重叠的两份 E10.5，每份 1,249 行，分别作 T 和 H。先用本批 R 对 T 和 H 对 T 的四项原始量定义参照，再代入报告式（4），逐行复制 R 必得 50 分。表 7 保留原始指标，改用公开 P2 的参照值，复制不再固定在 50。原始量的列名 des、dcs、mmd、css 依次指差异基因、变化方向、细胞状态分布、协变结构。复算只比较同一批次、同一套参照内的分差，不能用 P2 参数推定隐藏阶段的参照值。

## 二、取得授权数据后从头计算

通过 [Virtual Embryo Challenge 数据入口](https://virtualembryo.ai/challenge/data) 按官方流程取得允许使用的 T1 数据。E10.5 是 P3 开放的原验证数据，需有相应权限。获取受限时仍可运行第一节。没有封装原始矩阵、密钥或隐藏答案。保留原始文件名、原始稀疏矩阵和基因顺序。数据根目录下的结构如下。

```text
data/
  raw/T1/E8.5_RNA.h5ad
  raw/T1/E9.5_RNA.h5ad
  p3/T1/E10.5_RNA.h5ad
```

输入校验值见 experiments/t1-e125-20261126/raw_data.sha256。replay.py 会核对三份输入。脚本使用原 .X 中的 log1p(CP10K) 表达，核对 panels/ 下的基因顺序。投影前逆变换并重新缩放，均值在原对数空间计算。原矩阵中的显式零不计入检出。无需手工标准化或先过滤基因。正式模型不使用类型标签，历史标签基线和注释统计使用原始 obs.celltype。

原实验使用 macOS arm64、CPU、Python 3.14.6。requirements.txt 给出直接依赖版本。按原环境重建有助于稳定标签和文件校验值。建议在磁盘空间充足的电脑上分步运行，原始三个输入合计约 1.7 GiB，拟合会使用更多内存。以下为 macOS / Linux 示例，在解压目录执行。可把 python3.14 换成该版本解释器的实际路径。

```bash
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
DATA="/path/to/authorized/data"
python -B replay.py --part formal --data "$DATA" --out ../run-formal
python -B replay.py --part alpha --data "$DATA" --out ../run-alpha
python -B replay.py --part history --data "$DATA" --out ../run-history
```

三项可独立执行，也可以在新目录运行一次全流程。

```bash
python -B replay.py --part all --data "$DATA" --out ../run-all
```

每次 --out 指向包和数据目录以外、尚不存在的新目录。全量历史回测需要训练和重复评分，明显慢于只核对已保存表格。脚本在本地创建临时结果，历史流程优先以文件链接读取获准输入，系统不支持链接时使用副本。新生成的目录可能含受限数据及其路径，请留在本地。所有评估不调用比赛账号或提交接口。

### formal

正式模型的入口为 experiments/t1-e125-20261126/reproduce_damped_group.py。以种子 20261122 从前两期各选 1,500 行，拟合 20 维 PCA 和 12 群 K-means。分群、三期均值、交叉系数、最大余数配额、抽样及表达更新都在脚本中。使用同一来源的 2,000 行，非负系数上界 0.5，逐基因倍率界为 0.8 和 1.2。

formal/ 中生成 source_rows_E10.5.npy、parameters.npz、两份 h5ad、reproduction.json 和 reclassification.csv。程序核对来源索引摘要、系数、演算和文件摘要。additional.py 的 membership 对两份重建结果使用相同的归一化、PCA 投影与聚类中心，核对检查前后的逐群人数。若有当时提交的两份文件，可另加 --reference 指向所在目录，文件名为 copylast_E12.5.h5ad 和 damped_group_E12.5.h5ad，就能逐元素比较。包内 reproduction.json 记录本组对照结果。程序中的行索引和群号从 0 起，报告中的来源行和提交行从 1 起，群号仍从 0 起。

### alpha

程序依次执行 clip_check.py、summary.py、example.py、caps.py、score_caps.py、summarize.py、boundary_check.py，最后由 verify.py 汇总。分半检验用种子 20261122，从同一随机数序列依次抽取来源和 20 组拆分，交换两半共 40 次。允许负值的分支只设 0.5 上界，所有 480 个原始群系数都超过 −0.5，故在这些样本上等价于对称截断。脚本会逐行核对这一条件。

上限比较用种子 2026122250 起的 20 份三分划分，来源种子为 20261122、2026122201、2026122202、2026122203。并列容差为 1e-14，选择最小阈值。四项评分的来源和目标分别以 2026122051、2026122052 排列。每批先隔离目标和目标对照，再单独拆分估计与选参样本，种子从 2026122350 起。

### history

用前两期重新拟合分群，随后评估固定候选，脚本见 history/eval/。study/fit.py 与 study/protocol.md 还记录了早期 2,000 行方案的准备工作。正文的参照校准由 aligned.py 另按每批 1,706 行进行。主分析第 d 批（从 0 起）分别以 2026121960+d、2026121980+d、2026122000+d 确定来源、目标池和折半。复核批次使用与 alpha 四项评分相同的排列。compare24.py 只在前两期拟合 24 群，并逐批核对索引与 12 群分数。第 4.2 节的 24 群实验为本次报告补充，未参与正式方案选择。旧版研究脚本作为模块供上述流程调用，复现时统一使用 replay.py 入口。

history/ot/replay_core.py 从早期数据重训历史模型，校验当时七份候选的输出。OT 网络种子 20261115，两个隐层各 64 单元，局部解码对照的供体种子 2026122085。history/eval/ot.py 使用刚生成并核对摘要的模型，按 21 批重新计算三种还原方案。训练代码只读取早期数据，重建完成后才向评价工作目录提供 E10.5。正式预测、历史回测与同日留出的目标不同。

## 三、图表重建和复核范围

- 图 1 使用 analysis/trace/historical-alpha.csv 中直接回归和截断前交叉估计的系数，图 2 的三种实验时间线直接写在 paper/paper.tex 内。
- 图 3 按每一批四项加权总分计算 Q01 减 Q00、Q11 减 Q10。前一对按近期占比抽样，后一对按占比趋势抽样。每对共用来源，跨对不要求相同。图 4 使用 calibration/matched24.csv 的 21 组配对结果。图 5 来自 analysis/t1_alpha_20261222/results/cap/curves.csv，在各个上限下分别平均 80 组验证和检验误差。
- exhibits.py 重建 coefficients.tex、gains.tex、matched.tex 和 limits.tex，与 paper/ 的四个同名文件对应。另输出 complete.tex，可与附录表 A1 逐行对照。

以下记录区分了授权数据复跑、已保存结果的算术复核和隐藏测试评分。

- 原环境下两份正式矩阵都与提交原文件逐元素一致。两个历史表 216 行和 162 行、OT 的 63 行与归档结果相同。重跑的上限及四项实验各 CSV 数值相同。不同平台的浮点实现、稀疏运算、HDF5 序列化和并列排序可能使文件或聚类编号变化。程序遇到严格比对失败会停止，请先核对输入、平台和依赖版本。
- 表 8 的下限检验有一处值得复核的单精度差异。第 15 轮第一折有一行到第 0、4 群中心的平方距离都在 208.97 附近。checks/boundary.csv 中，C32、F32 使用数值相同的按行、按列存储的单精度投影矩阵。两个距离平方之差从 +0.00034 变为 −0.00010，换群行数从 13 到 14。按行存储并用双精度复算投影的 C64 也得到 13 行。另一种结果见 checks/alternate_lower/。此处属于 E10.5 同日分半检验，未改动任何正式预测。
- 本包在 clip_check.py 的 setup 中显式使用按行连续存储的载荷矩阵，与读取已保存缓存的方式一致。未改变原始值、群数、样本或系数。原环境重跑 20 次分半后，7 张表的逐项数值与原记录一致。boundary_check.py 会在授权复跑目录写出 alpha/boundary.csv。末位误差随平台而异，表中的两种排列用于检查敏感性。
- calibration/summary.csv 未列目标半样本 upper。history.csv 另列 upper 和配对重算的 matched12、matched24。复核的 9 批之间，参考样本 R 和评价样本 T、H 分别不重叠，重新分配的来源和 OT 供体不受此限制。12 批主分析和 9 批复核出自同一发育窗口，不能当作 21 个独立胚胎。
- 使用 [veckit 0.1.1](https://github.com/aristoteleo/veckit) 的 core_metrics.py，附 MIT 许可。见 [T1 评分规则](https://virtualembryo.ai/challenge/evaluation?section=scoring&task=1)。数据由 UCSD Neil Chi 团队生成，致谢 Qingquan Zhang、Neil Chi 及 Virtual Embryo Challenge。[数据论文](https://doi.org/10.64898/2026.12.10.773117)。
- 本组的[正式方案](https://github.com/2400010793/statistic/tree/bebda2ca8aeb2fcc929baff12b2de49005148868/experiments/t1-e125-20261126)、[历史 OT](https://github.com/2400010793/statistic/tree/df3f2bce05dc58f3b2b03d710ac1ad2ec54b18ba/experiments/t1-ot-history)与[截断实验](https://github.com/2400010793/statistic/tree/fd153af11152f0da4d62a2f34e6c48c81d4d6708/analysis/t1_alpha_20261222)分属不同分支。本包合并了报告使用的材料并附加新的配对比较，复核无需克隆仓库。
- 两份正式预测只用竞赛授权的三期数据。提交后的课堂研究把 24 群列为候选，在[比较 30 种参数组合](https://github.com/2400010793/statistic/blob/243ba807332c3f86bab2e1e12cb88db8a1602a56/analysis/t1_final_20261222/grid/design.md)时另行参考了 [NCBI GEO GSE193346](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE193346) 的 C57BL/6 心脏样本。外部窗口单独拟合，以 E14.5、E15.5、E16.5 预测 E18.5，不包含竞赛目标日龄。此处说明候选的由来。论文表 5、8、9 的计算仅使用竞赛数据，无需下载外部数据，也没有把两个窗口合并评分。
- paper/ 含可编辑的论文源文件与四份绘图源文件。使用带中文支持的 TeX Live，在该目录运行两次 xelatex -no-shell-escape paper.tex。此步仅用于重新排版，复核数据无需 TeX。
