# 怎样检查这批历史记录

[研究过程](README.md) · [36 个候选及代码入口](INDEX.md) · [文件来源与版本](sources.csv) · [本次复跑记录](replay_comparison.json)

## 只核对分数

在解压后的 `t1-ot-history` 目录执行下列命令。只用 Python 标准库，无需登录、下载表达矩阵或训练。

```bash
python3 -B verify.py
```

检查程序先核对 [SHA256SUMS](SHA256SUMS)，再将 36 个候选逐个与当轮运行记录对应。19 份回执同时核对模型名、评分时间、预测文件指纹、总分与四个技能分。未评分的 17 个模型保留空值。最后检查解码诊断和这次保留的 7 个复跑结果。程序读取存档，不向平台发送请求，也无法从回执还原隐藏答案。

## 复跑最优传输和解码

在新的 Python 环境中安装[版本清单](requirements-replay.txt)。自行从[比赛数据页](https://virtualembryo.ai/challenge/data)按授权取得 T1 的 E8.5 和 E9.5 输入，放在同一个目录，文件名为 `E8.5_RNA.h5ad` 与 `E9.5_RNA.h5ad`。本包附带仓库中已有的验证基因列名。无需提供 E10.5 或 E12.5 实测矩阵。

将下面的 `/path/to/T1` 换成上述输入目录。输出目录应当尚不存在，并且位于本资料包和输入目录之外。

```bash
python3 -m pip install -r requirements-replay.txt
python3 -B replay_core.py --data /path/to/T1 --out ../t1-ot-local-replay
```

程序先检查两份输入和四个脚本的指纹，再将原脚本复制到新目录，链接输入文件。系统不允许建立链接时会复制输入。训练日志和运行结果都写入新目录，最后在 `checks.json` 中列出实际和历史指纹。入口不会读取历史预测作为训练输入，不需要访问比赛账号。

| 顺序 | 原始脚本 | 两个线程变量的设置 | 重新生成的预测 |
|---|---|---:|---|
| 1 | [初始基线](analysis/scripts/fit_initial_t1.py) | 4 | 最近阶段重采样、同名均值平移 |
| 2 | [收缩与 PCA](analysis/scripts/fit_updated_t1.py) | 4 | 四分之一步长、20 维投影平移 |
| 3 | [神经 OT](analysis/scripts/fit_neural_transport_t1.py) | 4 | 原神经 OT、比例加权版 |
| 4 | [固定预测并改进解码](analysis/scripts/fit_decoder_t1.py) | 1 | 第 6 轮解码修正版 |

12 月 20 日在 macOS arm64、Python 3.14.6、NumPy 使用 OpenBLAS 0.3.31 的环境中，按表格同时设置 `OPENBLAS_NUM_THREADS` 和 `OMP_NUM_THREADS`，7 个输出文件均与历史回执中的 SHA-256 完全相同。也检查了每个矩阵的轴顺序、零值位置与数值。这次复跑没有产生新分数。直接使用本机默认线程设置的首次尝试中，只有 3 份文件逐字节一致。跨平台或数学库版本不同时，文件指纹可能发生变化，指纹不同本身无法量化模型误差。

以上验证只覆盖四个脚本。其余历史代码用于检查模型设计，部分依赖未收录的中间文件或外部队列。历史说明中的旧命令和“当前最佳”等字样反映当时状态。请用这里的独立入口复跑，避免在原实验目录中直接运行会覆盖同名文件的脚本。

## 资料范围和出处

- 11 月 17 日的[研究记录总索引](analysis/records/研究记录总索引.txt)按原样保存。它是事后整理的快照，包含 18 个已评分和 17 个未评分候选。另补入 11 月 21 日评分的 `r40_carry`。同名标签、无标签聚类、最终测试使用的分群方案各有适用阶段。
- [sources.csv](sources.csv) 中有 215 份来源材料。158 份与原文件逐字节一致，含全部 85 个历史脚本和 9 张原图。另 57 份为公开摘录或清理后的副本，包括 19 份回执。`verbatim` 表示原样，`public_excerpt` 表示为公开分享删除了本机路径、账户信息、提交标识、其他队伍信息或平台命令等。原文件和分享副本的两列 SHA-256 可以区分版本。独立编写的导航、校验和复跑入口另见全包校验清单。
- [原始官方成绩表](p2_scores.csv)与仓库 [11 月 24 日公布的汇总](https://github.com/2400010793/statistic/blob/641b1098c6d83244ab0c39f9d197b95e2da0728d/experiments/t1-r40/p2_scores.csv)一致。`scores/` 只保留核验所需字段。生成本资料包时已在本地逐一比对 36 个候选文件和记录中的哈希。未将官方原始表达矩阵、逐细胞预测、模型权重、排行榜账户快照、登录或提交工具放进资料包。
- 更多资料见[第 40 轮与外部 E9.25 回测](https://github.com/2400010793/statistic/blob/main/experiments/t1-r40/README.md)和[E12.5 独立研究](https://github.com/2400010793/statistic/blob/main/experiments/t1-e125-20261126/README.md)。历史本地回测、官方 E10.5 验证和 E12.5 测试分开看。
