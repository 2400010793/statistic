# E10.5 验证记录

每个模型名都对应一份预测文件。下表按官方评分时间排列，点击模型名可查该次评分回执保留的字段。点击“代码”可查当轮的入口，较晚的模型通常还要读取此前结果。

四列均为官方转换后的技能分，越高越好。表中的细胞分布、基因共变分别对应原表的 `mmd_u` 和 `variogram`，与本地计算的原始距离同名时要看清单位和方向。

[研究过程](README.md) · [原成绩表](p2_scores.csv) · [候选清单及预测文件哈希](candidates.json) · [11 月 17 日研究记录总索引](analysis/records/研究记录总索引.txt)

## 19 次官方验证

| 日期（UTC） | 模型与回执 | 总分 | 差异基因 | 变化方向 | 细胞分布 | 基因共变 | 当时的文件 |
|---|---|---:|---:|---:|---:|---:|---|
| 11-15 | [copy_last](scores/copy_last.json) | 46.7599 | 38.2398 | 51.6371 | 48.7436 | 48.3381 | [代码](analysis/scripts/fit_initial_t1.py) · [运行记录](analysis/results/initial_model/run_manifest.json) |
| 11-15 | [ridge_type_shift](scores/ridge_type_shift.json) | 47.1511 | 40.7197 | 53.6425 | 50.1988 | 42.5044 | [代码](analysis/scripts/fit_initial_t1.py) · [运行记录](analysis/results/initial_model/run_manifest.json) |
| 11-15 | [ridge_quarter](scores/ridge_quarter.json) | 46.5668 | 38.6979 | 52.7507 | 49.4528 | 44.3442 | [代码](analysis/scripts/fit_updated_t1.py) · [运行记录](analysis/results/update_round2/run_manifest.json) |
| 11-15 | [pca20_half](scores/pca20_half.json) | 46.9898 | 40.5015 | 53.3095 | 49.8371 | 42.9298 | [代码](analysis/scripts/fit_updated_t1.py) · [运行记录](analysis/results/update_round2/run_manifest.json) |
| 11-15 | [positive_ridge](scores/positive_ridge.json) | 47.5588 | 39.4408 | 52.2830 | 49.7934 | 48.4492 | [代码](analysis/scripts/fit_hurdle_t1.py) · [运行记录](analysis/results/hurdle_round3/run_manifest.json) |
| 11-15 | [hurdle_knn](scores/hurdle_knn.json) | 48.8307 | 40.5015 | 53.8986 | 51.2172 | 49.3275 | [代码](analysis/scripts/fit_hurdle_t1.py) · [运行记录](analysis/results/hurdle_round3/run_manifest.json) |
| 11-15 | [neural_ot](scores/neural_ot.json) | 48.9065 | 40.2128 | 53.2305 | 51.2733 | 50.8184 | [代码](analysis/scripts/fit_neural_transport_t1.py) · [运行记录](analysis/results/architecture_round4/run_manifest.json) |
| 11-15 | [neural_ot_growth](scores/neural_ot_growth.json) | 47.2643 | 38.7652 | 51.4288 | 49.9623 | 48.6354 | [代码](analysis/scripts/fit_neural_transport_t1.py) · [运行记录](analysis/results/architecture_round4/run_manifest.json) |
| 11-16 | [neural_ot_decode](scores/neural_ot_decode.json) | 50.7919 | 43.5458 | 53.8803 | 53.7910 | 51.4905 | [代码](analysis/scripts/fit_decoder_t1.py) · [运行记录](analysis/results/decoder_round6/run_manifest.json) |
| 11-16 | [neural_joint_support](scores/neural_joint_support.json) | 50.7881 | 42.8839 | 54.3323 | 53.9113 | 51.5534 | [代码](analysis/scripts/fit_joint_support_t1.py) · [运行记录](analysis/results/support_round8/run_manifest.json) |
| 11-16 | [gaussian_fixed_source](scores/gaussian_fixed_source.json) | 49.8177 | 43.2941 | 53.2951 | 51.8584 | 50.5645 | [代码](analysis/scripts/audit_decoder_anchors.py) · [运行记录](analysis/results/anchor_round12/run_manifest.json) |
| 11-16 | [neural_residual_half](scores/neural_residual_half.json) | 50.3722 | 43.5458 | 53.6643 | 52.7457 | 51.2299 | [代码](analysis/scripts/fit_neural_residual_shrink.py) · [运行记录](analysis/results/neural_shrink_round15/run_manifest.json) |
| 11-16 | [neural_crosslabel_debiased](scores/neural_crosslabel_debiased.json) | 50.7588 | 43.4608 | 53.7812 | 53.9004 | 51.3911 | [代码](analysis/scripts/audit_crosslabel_self_transport.py) · [运行记录](analysis/results/crosslabel_audit_round18/run_manifest.json) |
| 11-16 | [moving_ot_debiased](scores/moving_ot_debiased.json) | 50.1206 | 42.9645 | 53.5479 | 52.5263 | 51.1729 | [代码](analysis/scripts/fit_moving_shared_candidate.py) · [运行记录](analysis/results/moving_shared_round29/run_manifest.json) |
| 11-16 | [guarded_gene_axis_mmd](scores/guarded_gene_axis_mmd.json) | 50.0947 | 43.2941 | 53.6972 | 52.0962 | 51.0902 | [代码](analysis/scripts/fit_shared_gene_axis_candidate.py) · [运行记录](analysis/results/shared_gene_axis_round34/run_manifest.json) |
| 11-16 | [neural_expanded_protected_axis](scores/neural_expanded_protected_axis.json) | 50.7971 | 43.3784 | 53.9465 | 53.8821 | 51.5062 | [代码](analysis/scripts/fit_expanded_protection_candidate.py) · [运行记录](analysis/results/expanded_protection_round36/run_manifest.json) |
| 11-17 | [neural_population_direction](scores/neural_population_direction.json) | 51.0397 | 44.0535 | 54.1201 | 54.0984 | 51.3338 | [代码](analysis/scripts/fit_population_direction_candidate.py) · [运行记录](analysis/results/population_direction_round40/run_manifest.json) |
| 11-17 | [neural_orthogonal_mean_debias](scores/neural_orthogonal_mean_debias.json) | 50.7643 | 43.4608 | 54.0202 | 53.8201 | 51.2403 | [代码](analysis/scripts/fit_residual_population_candidate.py) · [运行记录](analysis/results/residual_population_round47/run_manifest.json) |
| 11-21 | [r40_carry](scores/r40_carry.json) | 50.6040 | 43.7145 | 53.7008 | 53.5159 | 50.9770 | [代码](analysis/scripts/pack_r40_carry.py) · [运行记录](analysis/results/r40_carry_integer/run_manifest.json) |

11 月 17 日索引收录前 18 个已评分候选。11 月 21 日的 `r40_carry` 为后续补充。`gaussian_fixed_source` 只有一份正式评分，不能套用到下表其他高斯模型上。

## 17 个没有官方评分的候选

这些方案都生成了文件并留有哈希。它们能回答方法设计或本地诊断问题，官方得分未知。

| 模型 | 实验目录 | 代码 | 计划 | 输出记录 |
|---|---|---|---|---|
| hurdle_quantile | quantile_round5 | [代码](analysis/scripts/fit_quantile_t1.py) | [计划](analysis/results/quantile_round5/experiment_plan.json) | [运行记录](analysis/results/quantile_round5/run_manifest.json) |
| neural_stable_support | support_round7 | [代码](analysis/scripts/fit_support_decoder_t1.py) | [计划](analysis/results/support_round7/experiment_plan.json) | [运行记录](analysis/results/support_round7/run_manifest.json) |
| gaussian_ot_decode | gaussian_round9 | [代码](analysis/scripts/fit_gaussian_transport_t1.py) | [计划](analysis/results/gaussian_round9/experiment_plan.json) | [运行记录](analysis/results/gaussian_round9/run_manifest.json) |
| adaptive_gaussian_decode | gaussian_round10 | [代码](analysis/scripts/fit_adaptive_gaussian_t1.py) | [计划](analysis/results/gaussian_round10/experiment_plan.json) | [运行记录](analysis/results/gaussian_round10/run_manifest.json) |
| gaussian_fixed_donor | anchor_round12 | [代码](analysis/scripts/audit_decoder_anchors.py) | [计划](analysis/results/anchor_round12/experiment_plan.json) | [运行记录](analysis/results/anchor_round12/run_manifest.json) |
| gaussian_adaptive_donor | anchor_round12 | [代码](analysis/scripts/audit_decoder_anchors.py) | [计划](analysis/results/anchor_round12/experiment_plan.json) | [运行记录](analysis/results/anchor_round12/run_manifest.json) |
| gaussian_adaptive_source | anchor_round12 | [代码](analysis/scripts/audit_decoder_anchors.py) | [计划](analysis/results/anchor_round12/experiment_plan.json) | [运行记录](analysis/results/anchor_round12/run_manifest.json) |
| neural_crosslabel_experts | crosslabel_round17 | [代码](analysis/scripts/fit_crosslabel_experts.py) | [计划](analysis/results/crosslabel_round17/experiment_plan.json) | [运行记录](analysis/results/crosslabel_round17/run_manifest.json) |
| neural_crosslabel_residual_axis | crosslabel_gene_round19 | [代码](analysis/scripts/fit_crosslabel_residual_axis.py) | [计划](analysis/results/crosslabel_gene_round19/experiment_plan.json) | [运行记录](analysis/results/crosslabel_gene_round19/run_manifest.json) |
| neural_crosslabel_pooled_axis | crosslabel_pool_round20 | [代码](analysis/scripts/fit_crosslabel_pooled_axis.py) | — | [运行记录](analysis/results/crosslabel_pool_round20/run_manifest.json) |
| neural_crosslabel_consensus_axis | crosslabel_consensus_round21 | [代码](analysis/scripts/fit_crosslabel_consensus_axis.py) | — | [运行记录](analysis/results/crosslabel_consensus_round21/run_manifest.json) |
| neural_crosslabel_guarded_axis | crosslabel_guarded_round22 | [代码](analysis/scripts/fit_crosslabel_guarded_axis.py) | — | [运行记录](analysis/results/crosslabel_guarded_round22/run_manifest.json) |
| neural_joint_family | joint_family_round24 | [代码](analysis/scripts/fit_joint_family_candidate.py) | [计划](analysis/results/joint_family_round24/experiment_plan.json) | [运行记录](analysis/results/joint_family_round24/run_manifest.json) |
| neural_joint_boundary | joint_boundary_round25 | [代码](analysis/scripts/fit_joint_boundary_candidate.py) | [计划](analysis/results/joint_boundary_round25/experiment_plan.json) | [运行记录](analysis/results/joint_boundary_round25/run_manifest.json) |
| noise_guarded_mmd | guarded_distribution_round33 | [代码](analysis/scripts/fit_guarded_distribution_candidates.py) | [计划](analysis/results/guarded_distribution_round33/experiment_plan.json) | [运行记录](analysis/results/guarded_distribution_round33/run_manifest.json) |
| symmetric_guarded_mmd | guarded_distribution_round33 | [代码](analysis/scripts/fit_guarded_distribution_candidates.py) | [计划](analysis/results/guarded_distribution_round33/experiment_plan.json) | [运行记录](analysis/results/guarded_distribution_round33/run_manifest.json) |
| neural_protected_gene_axis | protected_neural_round35 | [代码](analysis/scripts/fit_protected_neural_candidate.py) | [计划](analysis/results/protected_neural_round35/experiment_plan.json) | [运行记录](analysis/results/protected_neural_round35/run_manifest.json) |

每个候选的运行记录沿用生成时的描述。遇到“未提交”“当前最佳”等字眼时，请结合文件日期，并以上面的回执表核对后续状态。每次提交会收到反馈，这些结果参与了后续选择。
