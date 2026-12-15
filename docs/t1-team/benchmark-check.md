# 两个 Python 环境分别做什么

## 课程研究和离线核查

只读仓库汇总时，用 Python 3.11 以上的标准库即可。完整 T1 本地研究使用 Python 3.14.6 和[科研依赖](../../analysis/t1_joint_20261215/requirements.txt)。[复现说明](../../analysis/t1_joint_20261215/README.md)给出从原始数据重跑的顺序。取图和核查汇总都不需要官网账户或密钥。

## 旧 benchmark 的 113 个测试

旧基准项目的 [pyproject.toml](../../pyproject.toml) 指定 AnnData 低于 0.12。它和新实验的 AnnData 0.13.4 需要分开安装。此次检查使用独立的 CPython 3.12.16 环境，macOS arm64。以下是本机验证过的主要版本组合，不表示每一项都只能用这个版本，也不保证其他硬件上的轮子可用。

```bash
# 在仓库根目录运行。下载 Python 依赖和锁定的两份作者代码需联网。
python3.12 -m venv ../t1-benchmark-env
source ../t1-benchmark-env/bin/activate
python -m pip install -c docs/t1-team/constraints-benchmark-macos.txt '.[dev,papers]' statsmodels
python -m pip check
python -m virtual_embryo_benchmark models install WOT
python -m virtual_embryo_benchmark models install PRESCIENT
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python -m pytest -q -p no:cacheprovider
deactivate
```

[测试所用版本](constraints-benchmark-macos.txt)保留 SciPy 1.15.3、NumPy 2.2.6、pandas 2.3.3、AnnData 0.11.4 和 statsmodels 0.15.0。WOT 固定为 `ca5e94f05699997b01cf5ae13383f9810f0613f6`，PRESCIENT 固定为 `50971c7d495e8763eaa60f83af91f51555ed7ece`。这些第三方源文件仅用于基准项目测试，未用于新实验的拟合或评价，不随本次提交分发。

**遇到过的问题**　直接使用研究环境测试，AnnData 的行为和作者模型依赖均与旧测试不匹配。切回 AnnData 0.11.4 后，pandas 3 的字符串数组写入失败，WOT 还需要 statsmodels。处理这两项后仍有一例稀疏矩阵读取失败。小型 CSR 文件可重现 AnnData 0.11.4 调用的 `_validate_indices` 在测试所用 SciPy 1.18.1 上不存在。换到表中组合后 `pip check` 通过，原仓库测试 113 项通过，8 条警告，涉及索引自动转为字符串、稀疏矩阵结构修改以及 WOT 源文件的正则转义。没有更改旧基准源代码和测试条件。

基准套件、[新实验的八个故意改错测试](../../analysis/t1_joint_20261215/test_audits.py)、本地全数据复跑是三种不同的核查。通过基准套件只说明相应测试通过，不验证统计结论或隐藏测试成绩。
