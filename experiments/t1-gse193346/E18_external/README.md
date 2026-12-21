# 三期观测预测两天后的完整表达分布

2026-12-21 组内复核。这里包含核对用的汇总和逐批结果，未包含比赛表达数据、预测矩阵、单细胞条码、外部原始表达数据、账号或密钥。外部检验采用 [公开小鼠心脏 GSE193346](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE193346) 中的 C57BL/6。与竞赛数据完全分开。

## 一分钟核对计算

Python 3.11 以上并装有 NumPy 和 pandas 即可。

```sh
python3 summary.py checked
```

读取 splits、equal、unstratified 下的 36 个 CSV。校验每批来源配对、删减支持集、基线和上限、原值到技能分的换算与四项加权，重建四张结果表。receipt_summary.json 仅含 11 月两份原始预测的核验摘要。配对胜数按同一批次比较，同一窗口下的重复抽样不做跨胚胎推断。主分析的 rmse_full 对照 E18.5 全体 1,454 行均值。两个 300 行敏感性实验的 rmse_full 对照该批两半合并的 600 行均值。

## 从 GEO 重跑外部实验

推荐对解压副本进行，下载约 211 MiB。脚本按本次公开的 XDR 结构读取双层 gzip 中的首个 RNA counts 数据段，校验细胞 ID、非零数、总计数和维数。无需将整个 4.6 GiB 对象解压，也不会执行 R 文件中的代码。分段 SHA-256 与本次计数矩阵校验记录在 evidence/record.json。只为 E14.5、E15.5、E16.5 及 E18.5 生成分析矩阵。该研究还有其他年龄，严格排除其他年龄，未使用研究中基于混合年龄训练的嵌入或聚类。已查看过元数据的均值，不能称为事前盲测。

```sh
python3 -m pip install -r requirements.txt
curl -fsSL 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE193nnn/GSE193346/suppl/GSE193346_C57BL6_metadata.csv.gz' -o C57BL6_metadata.csv.gz
python3 fetch_prefix.py C57BL6 0 208
python3 extract.py C57BL6_metadata.csv.gz
python3 fit_ext.py
python3 score_ext.py 0 12
python3 sampling.py C57BL6_metadata.csv.gz 1
python3 sampling.py C57BL6_metadata.csv.gz 0
python3 summary.py rerun
python3 independent.py
```

参考环境为 macOS arm64、Python 3.14.6。建议使用单线程计算，脚本内部以 threadpoolctl 限制。跨平台的浮点和聚类差异可能导致结果略变。元数据 SHA-256 为 f3b54cc17337cf6a276dbd3770614cc88e119b77c57444cdadbdef889247d259。重跑时电子表格默认写到指定目录，分批 CSV 会更新解压副本。需要重画图时在已安装中文字体的机器上运行 python3 draw.py rerun。

## 怎么核对

- protocol.md 在外部评分之前确定，compare_sampling.md 为查看首批结果以后增加的取样敏感性核查。evidence/locked.json 记录看到外部目标表达之前的模型、参数、抽样及代码校验。主实验未使用 E17.5。对趋势配额替换了 29 个模板，固定来源的主要结论只比较同一配额与相同来源。
- 每个主实验选取 512 个 E16.5 细胞，按最近比例抽样。E18.5 随机切成互斥的 727 行与 727 行。用后者预测前者作为上限。所有候选使用相同的复制参照和目标划分。每项单独缩放后，依次按 0.25、0.25、0.30、0.20 合成。主实验和敏感性全部 36 批都有有效锚点。主要结果表和各附件仅描述本地相对结果。
- core_metrics.py 与本地 Virtual Embryo Challenge 工具包 common/core_metrics.py 字节相同，随附 MIT LICENSE。score_ext.py 对耗时的同批不变量复用拟合结果。independent.py 对首末两批的四个版本直接调用四项原函数，不缓存、不按块分解检验，核验记录见 evidence/direct_checks.json。
- original_formal.py 保留小组原三期提交算法供引用，fit_ext.py 导入其中的交叉估计、分群归属、行修正等函数。仅在持有课程比赛档案时，使用 python3 paired.py 原预测文件目录 原回执目录 checked，可另外复核官方文件指纹和权重。它不访问隐藏目标。正式方法与原始 E12.5 回执见 [组内仓库](https://github.com/2400010793/statistic/tree/641b1098c6d83244ab0c39f9d197b95e2da0728d/experiments/t1-e125-20261126/official)。
- 比赛数据归功于 Virtual Embryo Challenge 与 UCSD Neil Chi 团队。参见[数据使用规则](https://virtualembryo.ai/challenge/rules)和[公开展示说明](https://virtualembryo.ai/challenge/publish)。外部样本来自 GSE193346，该比较未作任何比赛提交。
