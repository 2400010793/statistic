"""Frozen four-arm E10.5 calibration diagnostic. No API calls or E12.5 truth.

Run with the project .venv and a fresh --output-dir. Historical files are read-only.
"""
import argparse
import hashlib
import json
import time
from importlib.metadata import version
from pathlib import Path

import anndata as ad
import numpy as np
from scipy.spatial.distance import cdist, pdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SEED, K, N = 20261122, 12, 2000
ARMS = ('copylast', 'global_cross', 'group_naive', 'group_cross')
METRICS = ('fixed_within_rmse', 'fixed_equal_rmse', 'pooled_rmse',
           'cosine', 'mmd2', 'covariance_rel', 'reassigned_cells')


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(out, name, value):
    (out / name).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                      allow_nan=False) + '\n')


def normlog(x):
    x = x.toarray() if hasattr(x, 'toarray') else x
    y = np.expm1(x.astype(np.float64))
    return np.log1p(y * (10000 / y.sum(1, keepdims=True))).astype(np.float32)


def project(x, pca, normalize=False):
    return np.concatenate([pca.transform(normlog(x[i:i+256]) if normalize else x[i:i+256])
                           for i in range(0, x.shape[0], 256)])


def group_stats(x, groups):
    counts = np.bincount(groups, minlength=K)
    if np.any(counts == 0):
        raise ValueError('An evaluation group is empty; do not silently drop it.')
    mu = np.stack([np.asarray(x[groups == k].sum(axis=0, dtype=np.float64)).ravel() / n
                   for k, n in enumerate(counts)])
    return counts / counts.sum(), mu


def sources(groups, rng):
    sizes = np.bincount(groups, minlength=K)
    exact = N * sizes / sizes.sum()
    quota = np.floor(exact).astype(int)
    quota[np.argsort(-(exact - quota), kind='stable')[:N-quota.sum()]] += 1
    return rng.permutation(np.concatenate([
        rng.choice(np.flatnonzero(groups == k), count, replace=False)
        for k, count in enumerate(quota)]))


def split_groups(groups, rng):
    pairs = [np.array_split(rng.permutation(np.flatnonzero(groups == k)), 2)
             for k in range(K)]
    return [np.concatenate([pair[f] for pair in pairs]) for f in range(2)]


def safe_ratio(num, den):
    return np.clip(np.divide(num, den, out=np.zeros_like(num), where=den > 0), 0, .5)


def fit_coefficients(a, b, ba, bb, calibration, weights):
    h = b - a
    numerator = .5 * (np.einsum('kg,kg->k', ba-a, calibration-bb)
                      + np.einsum('kg,kg->k', bb-a, calibration-ba))
    denominator = np.einsum('kg,kg->k', ba-a, bb-a)
    naive_numerator = np.einsum('kg,kg->k', h, calibration-b)
    naive_denominator = np.einsum('kg,kg->k', h, h)
    global_value = float(safe_ratio(np.array(weights @ numerator),
                                   np.array(weights @ denominator)))
    return {
        'copylast': np.zeros(K), 'global_cross': np.full(K, global_value),
        'group_naive': safe_ratio(naive_numerator, naive_denominator),
        'group_cross': safe_ratio(numerator, denominator),
    }, {'cross_numerator': numerator.tolist(), 'cross_denominator': denominator.tolist(),
        'naive_numerator': naive_numerator.tolist(), 'naive_denominator': naive_denominator.tolist(),
        'global_weights_E9': weights.tolist(), 'global_coefficient': global_value}


def modify(base, groups, a, b, coefficients):
    delta = coefficients[:, None] * (b-a)
    gain = np.clip(1 + np.divide(delta, b, out=np.zeros_like(delta), where=b > 0), .8, 1.2)
    pred = base.copy()
    for k, coefficient in enumerate(coefficients):
        if coefficient == 0:
            continue
        mask = groups == k
        counts = np.expm1(base[mask].astype(np.float64) * gain[k])
        pred[mask] = np.log1p(counts * (10000/counts.sum(1, keepdims=True)))
    assert np.isfinite(pred).all() and pred.min() >= 0
    assert np.array_equal(pred > 0, base > 0)
    for block in np.array_split(pred, 20):
        np.testing.assert_allclose(np.expm1(block.astype(np.float64)).sum(1), 10000, rtol=1e-5)
    return pred


def off_diagonal_mean(kernel):
    n = len(kernel)
    return float((kernel.sum()-np.trace(kernel))/(n*(n-1)))


class Evaluator:
    def __init__(self, y, gy, zy, center, pca, clusters, bandwidth, fold):
        self.weights, self.mu = group_stats(y, gy)
        self.center = center
        self.target_mean = self.weights @ self.mu
        self.actual = self.target_mean - center
        self.pca, self.clusters = pca, clusters
        self.bandwidth = bandwidth
        self.cov = np.cov(zy.T, ddof=1)
        rng = np.random.default_rng(20261220 + fold)
        self.target_subsets = np.array_split(rng.permutation(len(zy))[:6000], 3)
        self.samples = [zy[ix] for ix in self.target_subsets]
        assert all(len(v) == 2000 for v in self.samples)
        self.yy = [off_diagonal_mean(self.kernel(z, z)) for z in self.samples]

    def kernel(self, a, b):
        return np.exp(-cdist(a, b, 'sqeuclidean') / (2*self.bandwidth))

    def evaluate(self, pred, source_groups, copy):
        _, mu = group_stats(pred, source_groups)
        fixed_mse = np.mean((mu-self.mu)**2, axis=1)
        z = project(pred, self.pca)
        # Legacy reassignment used original log values, as in the historical evaluator.
        reassigned = self.clusters.predict(z)
        _, moved_mu = group_stats(pred, reassigned)
        moved_mse = np.mean((moved_mu-self.mu)**2, axis=1)
        avg = pred.mean(0, dtype=np.float64)
        d = avg - self.center
        cosine = float(d @ self.actual / (np.linalg.norm(d)*np.linalg.norm(self.actual)))
        xx = off_diagonal_mean(self.kernel(z, z))
        mmd = [xx+yy-2*self.kernel(z,t).mean() for yy,t in zip(self.yy,self.samples)]
        return {
            'fixed_within_rmse': float(np.sqrt(self.weights @ fixed_mse)),
            'fixed_equal_rmse': float(np.sqrt(fixed_mse.mean())),
            'fixed_group_rmse': np.sqrt(fixed_mse).tolist(),
            'legacy_reassigned_within_rmse': float(np.sqrt(self.weights @ moved_mse)),
            'pooled_rmse': float(np.sqrt(np.mean((avg-self.target_mean)**2))),
            'cosine': cosine, 'mmd2': float(np.mean(mmd)),
            'mmd2_target_batches': [float(v) for v in mmd],
            'covariance_rel': float(np.linalg.norm(np.cov(z.T,ddof=1)-self.cov)/np.linalg.norm(self.cov)),
            'reassigned_cells': int(np.sum(reassigned != source_groups)),
            'actual_edit_rms': float(np.sqrt(np.mean((pred.astype(np.float64)-copy)**2))),
            'prediction_array_sha256': hashlib.sha256(np.ascontiguousarray(pred).tobytes()).hexdigest(),
        }


def summarize(records):
    aggregates = {}
    for arm in ARMS:
        values = [v['metrics'] for v in records if v['arm'] == arm]
        aggregates[arm] = {metric: {'mean':float(np.mean([v[metric] for v in values])),
                                   'min':float(min(v[metric] for v in values)),
                                   'max':float(max(v[metric] for v in values))}
                           for metric in METRICS}
    comparisons = {}
    for comparator in ('copylast','global_cross','group_naive'):
        paired = []
        for fold in range(2):
            for pool in range(3):
                values = {r['arm']:r['metrics'] for r in records if r['fold']==fold and r['pool']==pool}
                baseline, current = values[comparator], values['group_cross']
                paired.append({'fold':fold,'pool':pool,
                               'relative_rmse_improvement':1-current['fixed_within_rmse']/baseline['fixed_within_rmse'],
                               'differences':{m:current[m]-baseline[m] for m in METRICS}})
        average_improvement = float(np.mean([p['relative_rmse_improvement'] for p in paired]))
        wins = sum(p['relative_rmse_improvement'] > 0 for p in paired)
        comparisons[comparator] = {
            'paired':paired, 'mean_relative_rmse_improvement':average_improvement,
            'rmse_wins_out_of_6':wins,
            'preregistered_component_criterion_met':bool(average_improvement >= .001 and wins >= 5),
            'equal_weight_mean_rmse_difference':float(np.mean([p['differences']['fixed_equal_rmse'] for p in paired])),
        }
    return {'aggregates':aggregates,'comparisons':comparisons,
            'scope':'E10.5 calibrated cell-holdout diagnostic, 2 folds x 3 source pools; no independent temporal or biological replicates.',
            'decision_rule':'mean paired relative primary-RMSE improvement >= 0.1% and wins >= 5/6',
            'official_scores_generated':False}


def write_report(out, summary, legacy):
    labels = {'copylast':'CopyLast','global_cross':'共同系数（交叉校正）',
              'group_naive':'群级系数（未校正）','group_cross':'群级系数（交叉校正）'}
    lines = ['# 分群收缩组件诊断：结果','',
             '**评价范围：E10.5 校准诊断。三个来源池、两个交叉校准折不构成六个独立发育时间点。没有新 E12.5 官方分数。**','',
             '## 全部方法的配对平均','',
             '| 方法 | 固定源群 RMSE ↓ | 等群 RMSE ↓ | 总体 RMSE ↓ | 方向余弦 ↑ | MMD² ↓ | 协方差误差 ↓ | 跨簇行数 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        v = summary['aggregates'][arm]
        lines.append('| '+labels[arm]+' | '+' | '.join(f'{v[m]["mean"]:.7f}' for m in METRICS)+' |')
    lines += ['', '## 运行前判据结果','']
    for baseline in ('global_cross','group_naive','copylast'):
        c = summary['comparisons'][baseline]
        verdict = '达到登记阈值' if c['preregistered_component_criterion_met'] else '未达到登记阈值'
        lines.append(f'- 完整群级交叉校正相对{labels[baseline]}：主 RMSE 平均相对改善 {100*c["mean_relative_rmse_improvement"]:.4f}%，{c["rmse_wins_out_of_6"]}/6 配对改善，{verdict}。等群 RMSE 差值 {c["equal_weight_mean_rmse_difference"]:+.8f}。')
    lines += ['', '## 解释边界','',
              '- 配对平均和范围描述当前文件的细胞抽样敏感性。没有按胚胎 ID 划分，没有时间重复显著性结论。',
              '- 共同系数仍保留每群自己的表达变化方向，只共享收缩强度。它不是给每群施加同一个表达向量。',
              '- 所有校准版本只用该折 E10.5 校准细胞定系数；评价半样本仅进入指标。整个研究仍属回顾性。',
              '- 主指标保留源细胞群标签，辅助指标重新归群。目标频率权重和等群权重均报告。',
              '- MMD² 和协方差在固定早期 PCA20 空间；带宽仅从 E9.5 冻结。它们不是官方归一化技能分。',
              '- 所有 24 个臂/折/来源池组合均保留在 results.json，逐群误差和目标子批 MMD² 未筛选。',
              '', '## 历史回放复核','',
              f'首来源池两折重算：{len(legacy)} 条历史指标记录全部通过相对容差 1e-6、绝对容差 2e-8。',
              '', '## 复跑','',
              '从项目根目录运行，指定一个新的输出目录：','',
              '```bash',
              '.venv/bin/python analysis/report_preparation_20261210/damped_component_ablation/run_experiment.py --output-dir analysis/report_preparation_20261210/damped_component_ablation/run_002',
              '```','',
              '结果范围与评价定义见上一级 protocol.md；冻结索引和参数见 frozen_design.npz。']
    (out/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    out=args.output_dir.resolve()
    if out.exists():
        parser.error('output-dir exists; select a fresh directory')
    out.mkdir(parents=True)
    t0=time.monotonic()
    paths=[ROOT/'data/raw/T1/E8.5_RNA.h5ad',ROOT/'data/raw/T1/E9.5_RNA.h5ad',ROOT/'data/p3/T1/E10.5_RNA.h5ad']
    olddir=ROOT/'analysis/results/p3_preparation/damped_group_forecast'
    panelpath=ROOT/'panels/T1__test.genes.txt'
    immutable=paths+[panelpath,HERE/'protocol.md',Path(__file__),olddir/'results.json',
                     olddir/'copylast_E12.5.h5ad',olddir/'damped_group_E12.5.h5ad']
    input_hashes={str(p.relative_to(ROOT)):sha(p) for p in immutable}
    save(out,'input_hashes.json',input_hashes)
    genes=panelpath.read_text().splitlines()
    data=[]
    for path in paths:
        obj=ad.read_h5ad(path)
        assert obj.var_names.tolist()==genes
        data.append(obj.X.tocsr())
        print('Read',path.name,obj.shape,flush=True)
        del obj
    e8,e9,e10=data
    rng=np.random.default_rng(SEED)
    train=np.vstack([normlog(x[rng.choice(x.shape[0],1500,replace=False)]) for x in data[:2]])
    pca=PCA(20,svd_solver='randomized',random_state=SEED).fit(train)
    clusters=KMeans(K,n_init=10,random_state=SEED).fit(pca.transform(train))
    del train
    groups=[clusters.predict(project(x,pca,normalize=True)) for x in data]
    print('Early-only grouping fitted',flush=True)
    g8,g9,g10=groups
    _,a=group_stats(e8,g8)
    w9,b=group_stats(e9,g9)
    middle_indices=split_groups(g9,np.random.default_rng(SEED))
    ba=group_stats(e9[middle_indices[0]],g9[middle_indices[0]])[1]
    bb=group_stats(e9[middle_indices[1]],g9[middle_indices[1]])[1]
    legacy_rng=np.random.default_rng(SEED)
    source_indices=[sources(g9,legacy_rng)]
    folds=split_groups(g10,legacy_rng)
    source_indices += [sources(g9,np.random.default_rng(seed)) for seed in (20261210,20261211)]
    assert all(len(np.unique(v))==N for v in source_indices)
    assert not np.intersect1d(folds[0],folds[1]).size
    np.testing.assert_array_equal(np.sort(np.concatenate(folds)),np.arange(e10.shape[0]))
    coeffs,details=[],[]
    for fold in range(2):
        calibration=group_stats(e10[folds[fold]],g10[folds[fold]])[1]
        arms,detail=fit_coefficients(a,b,ba,bb,calibration,w9)
        coeffs.append(arms);details.append(detail)
    z9=project(e9,pca)
    z10=project(e10,pca)
    rng=np.random.default_rng(20261210)
    bandwidth=float(np.median(pdist(z9[rng.choice(len(z9),1000,replace=False)],'sqeuclidean')))
    frozen={'sources':np.stack(source_indices),'source_groups':g9[np.stack(source_indices)],
            'early_means':a,'middle_means':b,'middle_A':ba,'middle_B':bb,
            'middle_indices_A':middle_indices[0],'middle_indices_B':middle_indices[1],
            'e10_fold0':folds[0],'e10_fold1':folds[1],
            'pca_mean':pca.mean_,'pca_components':pca.components_,
            'cluster_centers':clusters.cluster_centers_,'e10_groups':g10}
    for fold,arms in enumerate(coeffs):
        frozen.update({f'fold{fold}_{arm}_coefficients':coef for arm,coef in arms.items()})
    np.savez_compressed(out/'frozen_design.npz',**frozen)
    save(out,'fit_audit.json',{'coefficients':[{a:c.tolist() for a,c in v.items()} for v in coeffs],
                             'estimator_details':details,'bandwidth_squared':bandwidth,
                             'stage_shapes':[list(v.shape) for v in data],
                             'stage_group_counts':[np.bincount(g,minlength=K).tolist() for g in groups],
                             'calibration_sizes':[len(v) for v in folds],
                             'scope':'All coefficients frozen before evaluation',
                             'elapsed_seconds_before_evaluation':time.monotonic()-t0})
    print('All coefficients and indices frozen before evaluation',flush=True)
    center=w9 @ b
    historical=json.loads((olddir/'results.json').read_text())['replay']
    records,legacy=[],[]
    for fold in range(2):
        test=folds[1-fold]
        evaluator=Evaluator(e10[test],g10[test],z10[test],center,pca,clusters,bandwidth,fold)
        np.savez_compressed(out/f'evaluation_fold{fold}.npz',target_indices=test,
                            target_weights=evaluator.weights,
                            **{f'mmd_target_indices_{i}':test[ix] for i,ix in enumerate(evaluator.target_subsets)})
        for pool,ix in enumerate(source_indices):
            base=e9[ix].toarray();source_groups=g9[ix]
            for arm in ARMS:
                pred=modify(base,source_groups,a,b,coeffs[fold][arm])
                metric=evaluator.evaluate(pred,source_groups,base)
                if pool==0 and arm in ('copylast','group_cross'):
                    old=historical[fold]['copy' if arm=='copylast' else 'candidate']
                    vals={'within_group_rmse':metric['fixed_within_rmse'] if arm=='copylast' else metric['legacy_reassigned_within_rmse'],
                          'pooled_rmse':metric['pooled_rmse'],'pooled_change_cosine':metric['cosine']}
                    errors={key:abs(value-old[key]) for key,value in vals.items()}
                    for key,value in vals.items():
                        np.testing.assert_allclose(value,old[key],rtol=1e-6,atol=2e-8)
                    legacy.append({'fold':fold,'arm':arm,'absolute_errors':errors})
                records.append({'fold':fold,'pool':pool,'arm':arm,'metrics':metric})
                print(json.dumps({'fold':fold,'pool':pool,'arm':arm,**{m:round(metric[m],7) for m in METRICS}},ensure_ascii=False),flush=True)
                save(out,'results_partial.json',records)
                del pred
    summary=summarize(records)
    preservation={str(p.relative_to(ROOT)):sha(p)==input_hashes[str(p.relative_to(ROOT))] for p in immutable}
    assert all(preservation.values())
    result={'records':records,'summary':summary,'legacy_verification':legacy,
            'input_preservation':preservation,'elapsed_seconds':time.monotonic()-t0,
            'versions':{p:version(p) for p in ('numpy','scipy','pandas','anndata','scikit-learn','threadpoolctl')}}
    save(out,'results.json',result);save(out,'summary.json',summary)
    write_report(out,summary,legacy)
    print('Completed',out,'seconds',round(time.monotonic()-t0,1),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()
