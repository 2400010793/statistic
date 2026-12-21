# 用三期小鼠心脏数据预测两天后的表达分布

本目录提供 [GSE193346 的四期计数矩阵](input/C57BL6)、两套实验代码与逐批结果。可以直接读取矩阵做新实验，无需比赛账号、团队密钥或原始 R 对象。

## 数据与划分

| 日龄 | 细胞数 | 用途 |
|---|---:|---|
| [E14.5](input/C57BL6/E14.5.npz) | 821 | 拟合分群，估计起点 |
| [E15.5](input/C57BL6/E15.5.npz) | 1,733 | 拟合分群，分半估计趋势 |
| [E16.5](input/C57BL6/E16.5.npz) | 1,098 | 最近观测，提供预测模板 |
| [E18.5](input/C57BL6/E18.5.npz) | 1,454 | 留出评分，拟合时不读 |

共 5,106 个 C57BL/6 小鼠心脏细胞，未使用 E17.5。每个文件都是 SciPy CSR 稀疏矩阵，行是细胞，列对应 [genes.txt](input/C57BL6/genes.txt) 中依次列出的 30,976 个基因。数值是整数 RNA 计数，存为 float32。脚本载入后按细胞归一到 10,000，再取 log1p。各日龄的行号不表示同一细胞。校验信息见 [record.json](input/C57BL6/record.json)。

在本目录读取一张矩阵只需 SciPy。

```python
from pathlib import Path
from scipy import sparse

data = Path("input/C57BL6")
x = sparse.load_npz(data / "E16.5.npz")
genes = (data / "genes.txt").read_text(encoding="utf-8").splitlines()
assert x.shape == (1098, len(genes))
print(x.shape, x.nnz)
```

## 复现

从仓库根目录进入本目录。两套实验共享同一份输入。参考环境为 Python 3.14.6，依赖版本见 [requirements.txt](E18_external/requirements.txt)。

```sh
cd experiments/t1-gse193346
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r E18_external/requirements.txt
python3 verify.py
sh replay.sh
```

- `verify.py` 只需 NumPy、pandas 和 SciPy。它验证四期计数、基因顺序和数据指纹，再从已有逐批成绩重建九张汇总表，逐字节比对归档。跨系统或 pandas 版本变化可能影响 CSV 格式。
- `replay.sh` 在新建的 `replay/run.*` 内复制数据和代码，重新拟合两套实验并核对各自主分析第 1 批。它不访问网络，也不改动归档。聚类和浮点结果可能随平台变化，若断言未通过请先对照依赖版本和随机种子。
- 全批评分可在重跑生成的两个副本中分别执行 `python3 score_ext.py 0 12` 和 `python3 score_steps.py 0 12`。如需从 GEO 重新提取或做心腔均衡取样，按 [基础实验说明](E18_external/README.md) 和 [步长实验说明](steps/README.md) 获取原始元数据。这两个子目录保留了原复现包，子目录说明中有关不含矩阵的描述仅适用于各自的包。数据统一放在上层 input 目录。

## 结果怎么读

在同一批 E16.5 模板上，先固定每群名额，再比较是否修正表达。每批抽取 512 个模板，将 E18.5 随机分成各 727 个细胞的两份，分别用作评分目标和上限参照。复制校准为 50 分。主分析的 12 批均分如下。

| 方法 | 本地均分 |
|---|---:|
| 直接复制 | 50.0000 |
| 群内修正 α | 51.5773 |
| 群内修正 2α | 51.5238 |
| 按原速外推两步，保留基因倍率限制 | 50.4624 |

[基础实验汇总](E18_external/results) 包括检出处理、配额和两种取样复核。[步长实验汇总](steps/results) 比较外推幅度、截断范围与交叉估计。后者沿用前者的同一批样本。重复抽样只反映本窗口的样本变化，不能当作独立发育窗口。部分元数据在实验前已知，步长实验属于回顾性比较。外部回测与官方 E12.5 评分分开，未用外部表达参与竞赛提交。

## 署名与来源

- Li G、Feng W、Bais A，[*A single cell map of murine heart at embryonic and neonatal stages*，NCBI GEO GSE193346](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE193346)。从公开 C57BL6 Seurat 对象的 RNA counts 提取四期行，按元数据核对每个细胞的总计数和检出数，保留原基因顺序。参见 [GEO 数据使用说明](https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html)。
- 评分代码 core_metrics.py 来自 Virtual Embryo Challenge 工具包，保留[原 MIT 许可证](E18_external/LICENSE)。[组内正式算法](../t1-e125-20261126/reproduce_damped_group.py)提供群内修正参考。此目录未附带竞赛表达矩阵、预测文件或凭据。
