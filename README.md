# statistic

统计学习课程研究计划与复现实验记录。

## NeurIPS 2026 Virtual Embryo Challenge

**[期末书面报告 V3](docs/course-reports/04-final-report-v3/T1-final-report-v3.pdf)**　[实验与代码索引](docs/course-reports/04-final-report-v3/README.md) · [复现包](docs/course-reports/04-final-report-v3/T1_reproduction.zip) · [复现说明](docs/course-reports/04-final-report-v3/REPRODUCE.md) · [TeX 源码](docs/course-reports/04-final-report-v3/paper)

**[T1 课程材料归档](docs/course-reports/README.md)**　[开题](docs/course-reports/01-proposal/T1-proposal.pdf) · [中期](docs/course-reports/02-midterm/T1-midterm.pdf) · [42 页班级展示稿](docs/course-reports/03-final/T1-class-42.pptx) · [逐页备注](docs/course-reports/03-final/T1-class-42-notes.md) · [39 页版配套讲稿](docs/course-reports/03-final/T1-class-39-notes.docx)

**12 月 22 日期末汇报（22 页）**　[汇报入口](docs/t1-team/final-20261222/README.md) · [预览 PDF](docs/t1-team/final-20261222/T1-final.pdf) · [PPT](docs/t1-team/final-20261222/T1-final.pptx) · [讲稿和答疑](docs/t1-team/final-20261222/talk.md) · [各页数据与复算](analysis/t1_final_20261222/README.md)

正式 12 群模型在 E12.5 上从 68.7773 提高到 69.5202。24 群是后续的本地研究方案。汇报用第 7 行演示 24 群算法，并在附录用正式版第 38 行复核。运行 `python3 -B analysis/t1_final_20261222/verify.py` 可离线核对成绩与实验表。

**12 月 22 日汇报准备**　[十分钟研究主线和插图](docs/t1-team/research-20261215.md) · [全部证据](docs/t1-team/evidence.md) · [组员复核指引](docs/t1-team/README.md)

本轮聚焦一个问题。给定同样的 2,000 个名额，怎样兼顾未来的群构成、群内均值和基因协方差？[发育阶段分类与迁移](analysis/t1_clock_transfer_20261215/README.md)发现能分清过去两天的分数难以迁移。[配对选样与表达修正](analysis/t1_joint_20261215/README.md)显示，改选次数相同、早期增长得分相近时，按频率和方差分配使群内误差在五套划分都低于随机改选。直接对比只用群频率的版本，原判据未通过。所有新结论都属于 E10.5 回顾，不能换算成 E12.5 分数。

在仓库根目录用 Python 3.11 以上版本核查三组研究的汇总、原始评分回执和反例。无需下载原始数据。

```bash
python3 -B analysis/t1_joint_20261215/verify_all.py
```

**2026-12-15 课程实验与复现**　[方向、步长、抽样和评价分群](analysis/t1_readiness_20261215/README.md)。只用 E8.5、E9.5 确定预测。原 12 簇下前推 0.25 的群内 RMSE 降低 0.1483%，九种评价分群中有两种翻转。调整实际改动幅度后，各群方向和固定组成的共同方向也会交换排序。记录含负结果、数值修正和[本机复跑回执](analysis/t1_readiness_20261215/replay_check.json)。所有新分析均为历史目标回顾，没有新增官方分数。

**2026-12-10 组件实验**：[分群收缩的四组配对对照](analysis/report_preparation_20261210/damped_component_ablation/README.md)。已发布运行前方案、代码、冻结索引/参数和全部 24 条结果。E10.5 校准诊断支持群级强度优于共同强度，但交叉校正的群内 RMSE 略差于未校正版本；没有新增 E12.5 官方成绩。可先运行无需原始数据的结果一致性检查。

**2026-11-30 团队共用资料**：[从这里开始](docs/t1-team/README.md)。已补充实际提交方法、无 E12.5 真值的本地实验设计、主结论证据表、报告分工模板、独立预测复现入口，以及[两次 E12.5 官方自动评分](experiments/t1-e125-20261126/official/README.md)：CopyLast 68.7773，damped_group 69.5202，同源增益 0.7429。以下旧记录保留其编写时的状态；神经候选仍无 E12.5 官方评分。

**2026-11-26 P3研究更新**：已上传[独立审查、两步模型结果与复现入口](experiments/t1-e125-20261126/README.md)，以及[E12.5预测和完整复现包](https://github.com/2400010793/statistic/releases/tag/t1-e125-research-20261126)。两步训练改善已观察区间的拟合，但未来来源稳定性门槛未通过；E12.5无本地真值，不宣称新官方成绩。

**2026-11-24 团队进展**：R40 的 T1 官方验证分为 51.0397。组员可从[实验记录与复现入口](experiments/t1-r40/README.md)获取历史成绩、E9.25 回测和最新比赛时间。以下学习计划与验收记录保留编写时的日期。

[中文学习计划](docs/virtual-embryo-learning-plan.zh-CN.md)包含问题定义、比赛节点、官方与补充评价指标、文献脉络、论文复现、研究方向、团队分工、工程注意事项和基础知识清单。

建议以 **T1：未来发育阶段的单细胞表达分布预测**为课程主线，先复现官方基线，再选择一个生成动力学模型，最后围绕时间外推或细胞组成变化开展研究。

计划按 2026-10-11 至 2026-12-02 安排，默认 4 人团队；同时提供单人/双人版本。文献与官网核查记录见 [sources.json](docs/virtual-embryo/sources.json)。

## 2026 年 10 月的 benchmark 记录

以下是当时的工程验收。当下 T1 复现请使用上方 12 月 15 日入口。

[使用文档](docs/virtual-embryo-benchmark.zh-CN.md)说明下载、配置、模型和评分入口。已接入 10 个可运行模型标识：T1/T2 的 `copy_last`、`pseudobulk_shift`、`ot_linear`、`ot_flow`，T1 的作者代码适配 `wot_linear`、`prescient`，以及 T3 的 `wt_identity`、`shift_transfer`、`gene_ko`、`gene_zero`。本地评分使用官方 `veckit==0.1.1`。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[flow,papers,dev]'
python -m virtual_embryo_benchmark download --public-only
python -m virtual_embryo_benchmark demo --include-flow --include-papers --epochs 20
```

2026-10-13 已获取全部 6 个官方公开样例（每个 150 细胞，共约 16 MB）及 7 个提交规范文件；11 个模型/任务组合生成预测，6 个阶段相符的样例案例运行官方评分。E10.5 真值不可用的 5 个未来预测只检查输出与数值，指标记为空。样例用于工程检查，不构成论文复现、未见 KO 验证或官方有效提交。验收记录见[本地验证报告](docs/virtual-embryo-validation-2026-10-13.zh-CN.md)。

WOT 适配实际计算作者 OT 耦合，再显式线性外推；PRESCIENT 适配实际训练作者随机潜势模型，保存权重和 PCA。二者均为双快照比赛适配，未声称完整论文复现。WOT、PRESCIENT、TrajectoryNet、TIGON、CellOT、CPA、GEARS、Spateo、TorchCFM 和官方 scorer 的固定版本源码已获取，可通过 `models install --all` 重新获取；其余论文目前提供源码入口。

完整训练数据列入 9 个不重复文件的 catalog，仍需要官方授权地址。当前公开注册页显示 `Sign-in is not available yet.`。取得数据后填写本地 manifest 再执行 `download --all --manifest data/training-manifest.local.json`；隐藏测试真值不会下载。数据、源码副本、预测和环境均不进入 Git。
