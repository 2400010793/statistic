# 外推幅度、系数范围与估计方法

同一外部日龄窗口 GSE193346（C57BL/6）的配对比较，仅供组内复核。这里没有原始表达数据、竞赛真值、单细胞条码和个人凭据。先读 design.md 和 sensitivity.md。protocol.md 是早先研究原文，为让旧拟合脚本能校验指纹而保留。旧实验的基线回执位于 archive、archive_random、archive_equal，是本地成绩。

## 快速核对

解压后在包内运行，推荐 Python 3.11 以上，需 NumPy 和 pandas。重画图片还需 Matplotlib 及中文字体。无需下载数据。

```sh
python3 summary.py checked
python3 figures.py checked plots
```

summary.py 检查各批的来源、目标、参照和零值位置的摘要，对照上次保存的原方案与复制结果。另从四项原始值和上一轮参照独立换算所有记录，核验合成总分及分差。图片包含主分析三组及一个补充案例，另输出低分辨率预览供检查。

## 从公开数据重算

以下命令在单独解压的副本中运行，会覆盖副本内的同名统计结果。按本机安装方式指向对应 Python。先下载 GSE193346 元数据和 C57BL/6 RNA 计数所在的文件前缀（约 211 MiB）。解析器核对维度、ID、检出数和每行计数总量。仅提取 E14.5、E15.5、E16.5 和 E18.5。主拟合只读前三期。evidence/record.json 提供原始核验记录。脚本适配所记录的文件布局，不依赖 R 环境。

```sh
python3 -m pip install -r requirements.txt
curl -fsSL 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE193nnn/GSE193346/suppl/GSE193346_C57BL6_metadata.csv.gz' -o C57BL6_metadata.csv.gz
python3 fetch_prefix.py C57BL6 0 208
python3 extract.py C57BL6_metadata.csv.gz
python3 fit_ext.py
python3 fit_steps.py
python3 score_steps.py 0 12
python3 sensitivity.py random 0 12
python3 sensitivity.py equal 0 12
python3 inspect_des.py
python3 spot_check.py
python3 summary.py checked
python3 figures.py checked plots
```

- 本次复用了上一轮已核验的四期稀疏矩阵和冻结分组，另在 fit_steps.py 中重新拟合前三期，核对所有分组数量、E16.5 归群、两期群均值和固定种子系数。复现代码使用原种子与相同内存布局。不同系统、BLAS 和软件版本可能导致浮点数、聚类边界与分数变化。若原复核断言报错，请先核对输入和运行环境。
- score_steps.py 与 sensitivity.py 参数区间为从 0 开始、左闭右开。单批评分复用当批实测差异基因和实测 PCA，同一批相同系数的结果复用。spot_check.py 另外直接调用未经缓存的四个评分函数，重建第一批 2α。inspect_des.py 记录心腔均衡抽样第 9 批的名单变化。core_metrics.py 使用随附 MIT LICENSE。
- draws 记录主分析，check_random 与 check_equal 记录两套 300 行补充检查。复制与上限均按同批样本确定。主分析的 rmse_full 针对 1,454 个目标细胞的总体均值，补充检查针对当批合并后的 600 行。表中的组名 main、random、equal 分别为 512 行按群、300 行随机、300 行心腔均衡。胜负均按配对总分的未舍入值统计。
- β 为一次性施加在最近增量上的倍数。group_steps.csv 每行一个群。gain_checks.csv 的 groups_changed 和 rows_affected 相对原方法统计，sat_frac 与 avg_abs_gain 分别为全体 E16.5 正值位置中超过倍率边界的比例和裁剪后的平均绝对相对修正。repeats.csv 为 100 个分半种子的群系数，split_sd 按这 100 个截断后系数的总体标准差计算。
- 100 个种子用于估计平均系数。其中前 12 个种子分别独立生成预测并跑完 12 批评分。不能把 100 个种子视为 100 个时间窗口。主分析共 29 个方法标识，含与原方法完全重合的两个上限对照。另两套抽样各比较 16 个方法。732 条记录均保留，归档的旧成绩与 ceiling 行不计入 732。
- [外部数据](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE193346)及[正式算法出处](https://github.com/2400010793/statistic/blob/641b1098c6d83244ab0c39f9d197b95e2da0728d/experiments/t1-e125-20261126/reproduce_damped_group.py)。没有使用外部数据改变过往竞赛预测。
