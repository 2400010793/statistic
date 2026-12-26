# 统计学习 · Virtual Embryo T1 课程材料

**最新书面报告为 [V3 版 PDF](04-final-report-v3/T1-final-report-v3.pdf)**，正文 10 页。第 5 页区分三种实验，第 6 页比较两种抽样办法，第 8 页解释复制分数为什么会偏离 50。

**课堂实际使用的是 [42 页展示稿](03-final/T1-class-42.pptx)**，原文件名为 `统计学习期末汇报班级展示版(1).pptx`。

[逐页备注](03-final/T1-class-42-notes.md)与这份展示稿一一对应。想看我们如何抽出 2,000 个细胞、怎样修正表达值，可以直接读 [第 29–36 页补充讲稿](03-final/part-06.md)。

| 阶段 | 材料 | 阅读提示 |
| --- | --- | --- |
| 11 月 3 日开题 | [开题报告 PDF](01-proposal/T1-proposal.pdf) | 研究问题、初步设计和计划 |
| 11 月 17 日中期 | [中期报告 PDF](02-midterm/T1-midterm.pdf) · [Word 原稿](02-midterm/T1-midterm.docx) · [18 次评分记录](02-midterm/T1-midterm-scores.txt) | 这些分数来自当时的 P2 评测，和期末隐藏测试分开看 |
| 期末课堂实讲版，42 页 | [PPT](03-final/T1-class-42.pptx) · [逐页备注](03-final/T1-class-42-notes.md) · [第六部分讲稿](03-final/part-06.md) | 备注从这份 PPT 按页提取 |
| 期末展示早期版，39 页 | [PPT](03-final/T1-class-39.pptx) · [配套 Word 讲稿](03-final/T1-class-39-notes.docx) | 较早版本，讲稿页码只对应这一版 |
| 期末研究汇报，22 页 | [原目录](../t1-team/final-20261222/README.md) · [PDF](../t1-team/final-20261222/T1-final.pdf) · [PPT](../t1-team/final-20261222/T1-final.pptx) · [讲稿及答疑](../t1-team/final-20261222/talk.md) | 适合逐项核对实验和数字 |
| 期末书面报告 V3 | [报告](04-final-report-v3/T1-final-report-v3.pdf) · [复现包](04-final-report-v3/T1_reproduction.zip) · [运行说明](04-final-report-v3/REPRODUCE.md) · [TeX 源码](04-final-report-v3/paper) | [阅读和复算指引](04-final-report-v3/README.md) |

各阶段原件保留当时的署名。课程材料存档只记录文件版本，向老师和助教递交的情况另行确认。

## 研究索引

**怎样理解汇报里的两套参数？** E12.5 的两份正式回执对应复制基线 68.7773 和 12 群修正模型 69.5202。该修正模型把系数限制在 [0, 0.5]。42 页展示稿里还讲了后续研究的 24 群方案和允许负值的 [−0.5, 0.5] 区间。两份回执都没有测量这套新方案的成绩。

- [方法说明](../t1-team/method.md) · [E12.5 提交代码和复现步骤](../../experiments/t1-e125-20261126/README.md) · [正式评分回执](../../experiments/t1-e125-20261126/official/README.md)
- [E10.5 回测](../../experiments/t1-r40/README.md) · [抽样和修正实验](../../analysis/t1_joint_20261215/README.md) · [22 页版的数据与核算脚本](../../analysis/t1_final_20261222/README.md)
- 其他分支的研究记录按提交固定版本，分别为 [最优传输](https://github.com/2400010793/statistic/tree/df3f2bce05dc58f3b2b03d710ac1ad2ec54b18ba/experiments/t1-ot-history)、[检出率](https://github.com/2400010793/statistic/tree/5e0dc6d7cfab74a2f74a14977a7b18010f567f5a/analysis/t1_detection_20261220) 和 [外推系数与截断范围](https://github.com/2400010793/statistic/tree/fd153af11152f0da4d62a2f34e6c48c81d4d6708/analysis/t1_alpha_20261222)。

逐页备注保留了少量原始工作目录中的文件名。核对公开材料时请使用上面的链接，按实验名称查找，各版页码有差异。

下载本目录后，可在目录内运行 `shasum -a 256 -c SHA256SUMS` 核对各阶段的文件。
