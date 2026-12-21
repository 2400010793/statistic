"""Summarize paired metrics. Use the mean of individual fold RMSEs for both methods."""

import sys
from pathlib import Path

import pandas as pd

out = Path(sys.argv[1])
rep = pd.read_csv(out / "replays.csv")
gg = pd.read_csv(out / "by_group.csv")
n = rep.split.nunique()
assert len(rep) == 8 * n and len(gg) == 24 * n
assert not rep.duplicated(["split", "fold", "method"]).any()
rows = []
for metric in [
    "group4_rmse",
    "within_group_rmse",
    "pooled_rmse",
    "fixed_group4_rmse",
    "fixed_within_rmse",
]:
    X = rep.pivot(index=["split", "fold"], columns="method", values=metric)
    for name in ("copy", "clip", "only_4", "allow_negative"):
        dd = X["clip"] - X[name]
        avg = dd.groupby(level=0).mean()
        rows.append(
            dict(
                metric=metric,
                method=name,
                mean_rmse=X[name].mean(),
                reduction=dd.mean(),
                pct_reduction=100 * dd.mean() / X["clip"].mean(),
                fold_wins=(dd > 0).sum(),
                fold_count=len(dd),
                paired_split_wins=(avg > 0).sum(),
                split_count=n,
                minimum_change=dd.min(),
                maximum_change=dd.max(),
            )
        )
    if metric == "within_group_rmse":
        print(
            "only 4 fraction",
            (X["clip"] - X["only_4"]).mean() / (X["clip"] - X["allow_negative"]).mean(),
        )
df = pd.DataFrame(rows)
df.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
print(df.to_string(index=False, float_format=lambda t: f"{t:.8f}"))
rows = []
for k, sub in gg.groupby("group"):
    neg = sub.raw < 0
    d = sub.clip_fixed_rmse - sub.allow_fixed_rmse
    rows.append(
        dict(
            group=k,
            mean_alpha=sub.raw.mean(),
            min_alpha=sub.raw.min(),
            max_alpha=sub.raw.max(),
            negative_count=neg.sum(),
            fold_count=len(sub),
            n_better_fixed=(d > 0).sum(),
            n_worse_fixed=(d < 0).sum(),
            mean_rmse_difference_fixed=d.mean(),
        )
    )
result = pd.DataFrame(rows)
result.to_csv(out / "group_summary.csv", index=False, encoding="utf-8-sig")
print(result.to_string(index=False, float_format=lambda t: f"{t:.8f}"))
