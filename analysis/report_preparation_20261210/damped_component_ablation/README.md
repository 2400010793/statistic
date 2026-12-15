# 分群收缩组件实验（2026-12-10）

本实验检验 `damped_group` 的收益来自共同收缩、各群不同的收缩强度，还是共享中间阶段误差的交叉分半校正。成功运行的完整记录为 [run_002](run_002/report.md)，共 4 个版本 × 2 个校准折 × 3 批源细胞 = 24 条结果，没有筛选最好的一批。

**这是使用 E10.5 校准的回顾性诊断，不是未见时间点的预测验证。没有使用 E12.5 真值，也没有产生新的官方得分。** 两个折与三个源池描述细胞抽样敏感性，不是六个独立发育时点或胚胎。

## 主要发现

以下数值为六个配对配置的平均值，越小越好；方向余弦例外，越大越好。

| 版本 | 固定源群 RMSE | 等群 RMSE | 总体 RMSE | 方向余弦 | MMD² | 协方差相对误差 |
|---|---:|---:|---:|---:|---:|---:|
| CopyLast | 0.0711960 | 0.0701879 | 0.0656130 | -0.0330691 | 0.0848062 | 0.8034574 |
| 共同系数、交叉校正 | 0.0709444 | 0.0697950 | 0.0651196 | 0.0742683 | 0.0832158 | 0.8024657 |
| 群级系数、未校正 | 0.0705964 | 0.0692798 | 0.0650238 | 0.0894795 | 0.0826523 | 0.8048045 |
| 群级系数、交叉校正 | 0.0706298 | 0.0693195 | 0.0649331 | 0.1034584 | 0.0824170 | 0.8034932 |

- 群级交叉校正相对共同系数：主 RMSE 平均配对相对降低 **0.4436%**，6/6 配对改善，达到事前登记的 0.1% 与至少 5/6 改善判据。这支持当前诊断中不同群使用不同强度。
- 群级交叉校正相对未校正群系数：主 RMSE **变差 0.0472%**，0/6 配对改善，等群 RMSE 也变差。因此没有证据支持“交叉校正额外降低群内均值误差”。它改善了总体方向和 MMD²，表现为指标间的取舍。
- 群级交叉校正相对 CopyLast：主 RMSE 降低 0.7956%；协方差误差却从 0.8034574 升到 0.8034932。共同系数的协方差误差也比完整版本低，不能称完整版本全指标最好。

主指标在全 32,285 基因的 log1p(CP10K) 空间计算，固定源细胞的群标签，按 E10.5 评价半样本的群比例加权；另报等群权重。MMD² 与协方差在仅由 E8.5/E9.5 学习的 PCA20 空间计算。核、采样与权重的完整定义见 [运行前方案](protocol.md)。这些本地指标不等于官方归一化技能分。

## 怎样做到公平比较

所有版本共用早期分群、每个源池的 2,000 个 E9.5 细胞、校准/评价索引、方向、增益裁剪范围 [0.8, 1.2] 和 CP10K 归一化。共同系数版本仍沿各群自己的表达方向修改，只把强度共享为一个标量。每折先冻结所有系数，再评价另一半 E10.5。

最近的旧实验是 `analysis/scripts/build_t1_damped_group_candidate.py`，只比较 CopyLast 和完整群级版本。本次新增共同系数与未校正群系数对照，并固定来源标签评价，补等群权重、MMD²、协方差与重新归群审计。首源池复用旧实验的索引生成过程，独立重算旧两折的四条记录、每条三个指标，最大绝对差为 0。

诊断从 E9.5 出发、沿 E8.5→E9.5 方向修改；正式 E12.5 预测从 E10.5 出发、沿 E9.5→E10.5 方向修改。不能把本实验的排序直接当成 E12.5 的排序。

## 先读结果，不需要原始数据

- [protocol.md](protocol.md)：运行前方案、失败判据及数值修正记录。
- [run_002/report.md](run_002/report.md)：可读结果表与限制。
- [run_002/results.json](run_002/results.json)：24 条完整结果、逐群误差、各目标子批 MMD²、矩阵哈希、历史重算与输入保全检查。
- [run_002/summary.json](run_002/summary.json)：所有方法的均值/范围和六个配对差值。
- [run_002/fit_audit.json](run_002/fit_audit.json)：各折系数、估计分子分母、细胞数、带宽。
- `run_002/frozen_design.npz`：源细胞与分半索引、早期群均值、PCA/聚类参数、四组系数。
- `run_002/evaluation_fold*.npz`：评价细胞与三个 MMD 目标子样本索引。
- [run_002/input_hashes.json](run_002/input_hashes.json)：输入、原实验代码与方案的 SHA-256。
- [artifact_hashes.json](artifact_hashes.json)：本次发布的原实验文件校验值。

仓库根目录执行下列命令即可检查发布文件、24 条结果的汇总和事前判据；只需 Python 标准库，不需要数据或 API 密钥。这是保存结果的一致性检查，不是重新从表达矩阵计算指标：

```bash
python3 analysis/report_preparation_20261210/damped_component_ablation/verify_saved_results.py
```

## 从原始数据完整复跑

**12 月 15 日更新**　从三份授权原始数据重建必需输入时，建议使用[统一复跑脚本和依赖说明](../../t1_readiness_20261215/README.md)，无需下载历史大包。以下保留当时的独立运行方法。

先从 [已有 Release](https://github.com/2400010793/statistic/releases/tag/t1-e125-research-20261126) 下载 `T1-research-replay-20261126.zip`。将包中 `panels/` 和 `analysis/results/p3_preparation/damped_group_forecast/` 放到仓库根目录下对应位置；无需覆盖当前仓库的其他文件。原始数据需由有访问权限的组员取得，本仓库不提供数据或凭据。

脚本要求的文件布局：

```text
仓库根目录/
  data/raw/T1/E8.5_RNA.h5ad
  data/raw/T1/E9.5_RNA.h5ad
  data/p3/T1/E10.5_RNA.h5ad
  panels/T1__test.genes.txt
  analysis/results/p3_preparation/damped_group_forecast/
    results.json
    copylast_E12.5.h5ad
    damped_group_E12.5.h5ad
  analysis/report_preparation_20261210/damped_component_ablation/
    run_experiment.py
    protocol.md
```

两个旧预测文件只用于前后哈希检查，不参与新方法拟合或评价；旧 `results.json` 用于独立重算后的历史数值核对。无需联网或调用官方 API。

原运行环境为 macOS arm64、Python 3.14.6，软件版本见 [requirements.txt](requirements.txt) 和结果 JSON。新建环境可运行 `python3.14 -m venv .venv`；已有项目环境可直接使用。依赖安装与实验命令均从仓库根目录执行：

```bash
.venv/bin/python -m pip install -r analysis/report_preparation_20261210/damped_component_ablation/requirements.txt
.venv/bin/python analysis/report_preparation_20261210/damped_component_ablation/run_experiment.py --output-dir analysis/report_preparation_20261210/damped_component_ablation/run_003
```

输出目录必须不存在，脚本拒绝覆盖旧结果。原成功运行约 111 秒；其他机器的耗时、浮点末位与聚类结果可能不同。脚本中的随机种子均已冻结；如果跨平台历史核对失败，应保留输出并调查数值差异，不为通过检查改动参数。

`run_001` 因稀疏均值中间精度导致历史余弦差约 3.54e-6，在首个 CopyLast 核对处停止。改用 float64 群均值加权重建总体均值后运行 `run_002`；原脚本和方案保持成功运行时的版本。两次冻结数组逐项一致，见 [修正审计](run_002/numerical_fix_audit.json)。失败运行的重复冻结文件保留在作者本地，本仓库发布成功运行的完整最终结果，不重复上传中间的 `results_partial.json`。

以上仅为实验代码和研究记录；汇报幻灯片和讲稿不在此次更新中。
