# 从结果表核对，或从原始数据重跑

## 只核对已有结果

在本目录运行 `python3 verify.py`。只需要 Python 3.10 以上的标准库。程序核对分半结果、交叉选参、各批得分及摘要的一致性，不读取原始矩阵。

## 复现实验

从仓库根目录开始。使用 Python 3.14.6 和原实验的[依赖版本](../../experiments/t1-e125-20261126/requirements-damped.txt)。DATA 指向已获授权的比赛 data 目录，三个输入文件的名称和校验值见[数据清单](../../experiments/t1-e125-20261126/raw_data.sha256)。

```sh
python3.14 -m venv .venv-alpha
. .venv-alpha/bin/activate
python -m pip install -r experiments/t1-e125-20261126/requirements-damped.txt
cd analysis/t1_alpha_20261222
DATA="/path/to/virtual-embryo-challenge/data"
mkdir -p private
python clip_check.py --data "$DATA" --out private/lower --cache private/clusters.npz --repetitions 20
python summary.py private/lower
python example.py "$DATA" private/lower private/clusters.npz
python caps.py --data "$DATA" --out private/cap --cache private/clusters.npz
python score_caps.py --data "$DATA" --out private/cap --cache private/clusters.npz
python summarize.py private/cap
python verify.py private
```

第一次运行请使用新缓存路径。后续步骤共用同一缓存，包含中心和各阶段分群编号，仅在本地保存。查阅[原预测代码](../../experiments/t1-e125-20261126/reproduce_damped_group.py)、[原始分半结果](../results/p3_preparation/damped_group_forecast/results.json)和[方法说明](../../docs/t1-team/method.md)。脚本复用仓库里的基因面板和预测函数。

可选绘图使用 matplotlib 3.11.0。运行 `python figure.py private/cap private/comparison.png`。默认使用 macOS 的 Hiragino Sans GB，其他平台可通过 CN_FONT 环境变量指定中文字体路径。

## 如何读结果

- [负值检验](results/lower/)固定原分群中心、E9.5 交叉分半和同一批 2,000 个来源细胞。allow_negative 只移除下限，保留 0.5 上限。only_4 只放开第 4 群，作为事后解释。每群每轮的原始 α 都大于 −0.5，因此本次移除下限与对称截断 0.5 计算相同。Dlk1 是按第 4 群两段变化乘积最负选出的说明性例子。
- [上限检验](results/cap/)中，候选为 0 到 0.60 每 0.05 一档、0.75、1.00 与不截断。legacy 单独作为原方案对照。并列容差 1e−14，取其中最小的阈值。fit.csv 存 20 份拟合值，curves.csv 为逐阈值结果，choices.csv 存验证集选择和留出误差。full.csv 使用完整三期数据，受影响行数按系数变化的群统计。
- weighted 先对每群的基因均值误差平方取平均，再按检验样本中各群占比加权，最后开平方。按原方法对调整后的细胞重新分群。fixed 固定来源群，pooled 比较整体均值。均先计算每轮 RMSE 再对各轮取平均。所有方案保留原有表达零位、归一化前的基因乘数 0.8 到 1.2 和逐行归一化。
- [四项检验](results/cap/four.csv)每批先排除检验与上锚两份细胞，将剩余 E10.5 分半用于估计与选参。不同批次检验细胞互不重叠，训练样本会重叠。用本地[比赛评分代码](vendor/core_metrics.py)核对之前的[参考值](anchors.csv)。复制逐项 50 分，上锚逐项 100 分。DES、DCS、MMD、CSS 的权重为 25%、25%、30%、20%。代码沿用[原许可](vendor/LICENSE)。
- 重新运行时浮点库及其版本可能影响边界处的分类和并列。verify.py 检查表格间的算术关系，无法验证原始样本的划分，划分由实验脚本中的断言检查。
