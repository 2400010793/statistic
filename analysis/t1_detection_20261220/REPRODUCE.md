# 怎样核对这篇组内分享

[返回分享稿](README.md) · [实验设计](plan.md) · [看到初步结果后的追加设计](follow.md)

## 在自己的电脑上查分

切换到本分支的 `analysis/t1_detection_20261220`。Python 3.11 及以上版本只用标准库就能执行以下命令，无需原始数据。请保留 Python 默认断言。

```bash
python3 -B verify.py
```

脚本从 [525 行逐批记录](results/final.csv) 的四项原值重新计算 21 批 ×（24 种方案＋1 个上限参照）的得分，并核对逐批样本指纹、两端锚点、汇总分数、配对胜数、分项贡献和检出数分解。能核对记录内部是否一致，不能替代读取原始矩阵重新做预测。原始数据、模型参数、原始教学资料和单细胞预测矩阵均未随附。

- [中文成绩单](results/scores.csv) 列出每个方案的两组均分和超过 50 的批数。分项是 0–100 尺度的分数。
- [完整均值表](results/means.csv) 中 `nz_mean` 是平均每行正值数，`nz_sd` 是各批标准差再取平均，`target_` 对应目标。全样本统计另见 [stages.csv](results/stages.csv) 及 [各群分解](results/breakdown.csv)。
- [配对比较](results/paired.csv) 的分差是 left 减 right，四项列已乘权重，求和等于总分差。wins 指严格高于右侧方案的批数。
- 主分析用 main 的 12 批，复核用 disjoint 的 9 批。后者内部参考、目标和上限样本分别无重复，按配额从参考外补入的来源细胞可能重复。两组不合并推断显著性。

## 在代码里找方法

| 记号 | 含义 | 代码 |
|---|---|---|
| copy | 原样交出整份 E9.5 评分参考 | [aligned.py](aligned.py) |
| Q00 / Q01 | 沿用 E9.5 群比例分配名额，尾位 1 时加群内修正 | [分配与最少换行](aligned.py) |
| Q10 / Q11 | 当前占比乘两期占比之比的四次方根，归一化再分配，尾位同上 | [群内修正](study/common.py) |
| cluster / labels50 | 固定参考细胞，按 12 群修正四分之一步或按同名标签修正半步 | [早期拟合](study/fit.py) |
| base / pois / repeat | 不处理、泊松重抽、换种子重抽 | [capture.py](capture.py) |
| mask / random | 保留泊松检出的位置、在同一行打乱这些位置，两者沿用原修正正值后重新归一化 | [capture.py](capture.py) |
| u10 / u20 / u30 | 分别以 10%、20%、30% 的概率独立将非零项置零，整行重新归一化 | [follow.py](follow.py) |

在固定配额下对比 Q11 与 Q10，二者使用相同模板。u20 使用同一批均匀随机数，原正值位置一致，因此删减位置一致。泊松的均值受输入影响，使用同一种子不保证同一检出位置。只有 mask 与 random 这对比较在总数固定、保留值规则相同时专门考察位置选择。泊松深度假定模板行最小线性正值对应一次捕获，无法验证所有行都满足，也可能重复引入测量噪声。

[account.py](account.py) 只做事后诊断，固定早期中心后对三期逐行统计正值数。把群占比记为 p、群内平均检出数记为 m，逐群计算 (p10−p9)(m10+m9)/2 和 (m10−m9)(p10+p9)/2，再分别求和。两项合计恰好为总体均值差。分群定义改变时，这种分解也可能改变。

## 分数为什么能精确对齐

采用 [官方开源指标实现](vendor/core_metrics.py) 和随附 [MIT 许可证](vendor/LICENSE)，来源为 [Virtual Embryo Challenge 的 veckit](https://github.com/aristoteleo/veckit)。[回测调用](research/backtest.py) 在每批内复用相同的真实差异基因和目标 PCA。DES 差异基因恢复占 25%，DCS 变化方向占 25%，MMD 细胞分布占 30%，CSS 基因对差异结构占 20%。后两项原值越小越好，换算分统一为越高越好。

每批用 1,706 个 E9.5 参考 R 和两份互不重叠的 E10.5 样本 T、H，各 1,249 行。以 R 对 T 的原值为基准，以 H 对 T 的原值为上限。每项令 A 为基准到上限的距离，B 为候选到上限的距离，超过上限时 B 取零。分项为 100 × A / (A + B)。按权重求和，再跨批平均。[T1-val.json](research/T1-val.json) 提供面板尺寸，其中固定锚点不用于本文最终分数。汇总用单线程重算的上下参照消除线程间浮点尾差。该设计用于本地诊断，与官网提交条件有别。

## 已有授权数据时重跑

这一步需要本地原始文件和 [锁定的 Python 依赖](study/requirements.txt)。将 DATA 设为有 raw/T1/E8.5_RNA.h5ad、raw/T1/E9.5_RNA.h5ad、p3/T1/E10.5_RNA.h5ad 的根目录。请在本实验目录的独立副本中执行，不要把模型、输入或中间预测上传。先在原环境用两线程重建早期模型和旧对照，然后在单线程运行新增模拟。以下的 python3 需指向装好依赖的环境。

```bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python3 -B study/fit.py --data "$DATA" --run rebuilt
python3 -B -c 'import json,pathlib,shutil; p=pathlib.Path; assert json.loads(p("rebuilt/freeze.json").read_text())==json.loads(p("runB/freeze.json").read_text()); shutil.copyfile("rebuilt/early.npz","runB/early.npz")'
python3 -B aligned.py main "$DATA"
python3 -B aligned.py disjoint "$DATA"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for script in capture.py follow.py; do
  python3 -B "$script" main "$DATA" 0 12
  python3 -B "$script" disjoint "$DATA" 0 9
done
python3 -B account.py "$DATA"
python3 -B summary.py
```

如果已有同一版冻结文件，可直接将核过指纹的 early.npz 放入 runB，跳过前两条 Python 命令。study/protocol.md 是原 2,000 行研究的历史拟合记录，本文的行数和分组以 plan.md、follow.md 为准。previous_raw.csv 用来核对旧划分。请从本目录调用脚本，不要单跑早期研究模块的命令行入口。不同平台或数值库可能改变模型指纹。若检查失败，需先核对环境，不能把新拟合作为原模型的精确重放。

重跑会在当前目录生成 final.csv、means.csv、paired.csv、成绩对照.csv、stages.csv 和 breakdown.csv，可与 results 目录中原版逐项核对。verify.py 默认始终核对 results 下的已发布记录。
