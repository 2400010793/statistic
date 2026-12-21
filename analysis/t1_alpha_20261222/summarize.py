"""Paired summaries. Within each trial compare only methods using the same evaluation cells."""

import csv
import statistics
import sys
from collections import Counter
from pathlib import Path

out = Path(sys.argv[1])


def read(name):
    with (out / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (out / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def avg(rows, k):
    return statistics.fmean(float(v[k]) for v in rows)


def paired(x, base, lower=True, tol=1e-13):
    diff = [(b - a) * (1 if lower else -1) for a, b in zip(x, base, strict=True)]
    m = statistics.fmean(diff)
    return dict(
        improvement=m,
        pct=100 * m / statistics.fmean(base),
        win=sum(v > tol for v in diff),
        tie=sum(abs(v) <= tol for v in diff),
        loss=sum(v < -tol for v in diff),
        smallest=min(diff),
        largest=max(diff),
    )


ch = read("choices.csv")
lines = read("curves.csv")
fit = read("fit.csv")
seeds = list(dict.fromkeys(v["source_seed"] for v in ch))
assert len(ch) == 3 * len(fit) * len(seeds) and len(lines) == 17 * len(fit) * len(seeds)
assert all(sum(int(v[k]) for k in ["n_fit", "n_val", "n_test"]) == 24979 for v in fit)
methods = list(dict.fromkeys(v["limit"] for v in lines))
dist = []
curve = []
for seed in ["all"] + seeds:
    g = [r for r in ch if r["source_seed"] == seed or seed == "all"]
    for criterion in ["weighted", "fixed", "pooled"]:
        rows = [r for r in g if r["criterion"] == criterion]
        d = Counter(v["limit"] for v in rows)
        res = dict(
            seed=seed,
            metric=criterion,
            n=len(rows),
            minimizers=" ".join(f"{name}={d[name]}" for name in sorted(d)),
            tied_optimum=sum("," in v["ties"] for v in rows),
            free_among_best=sum("free" in v["ties"] for v in rows),
            cap50_among_best=sum("0.50" in v["ties"] for v in rows),
            test_chosen=avg(rows, "test_chosen"),
            test50=avg(rows, "test_50"),
            **paired([float(v["test_chosen"]) for v in rows], [float(v["test_50"]) for v in rows]),
        )
        dist.append(res)
        if seed == "all" or criterion == "weighted":
            print(
                seed,
                criterion,
                d,
                res["free_among_best"],
                res["cap50_among_best"],
                res["pct"],
                res["win"],
                res["tie"],
                res["loss"],
            )

    def subset(method):
        return [
            r for r in lines if r["limit"] == method and (seed == "all" or r["source_seed"] == seed)
        ]

    ref = subset("0.50")
    t = [r for r in g if r["criterion"] == "weighted"]
    for method in methods + ["tuned"]:
        rows = t if method == "tuned" else subset(method)
        assert [(r["source_seed"], r["trial"]) for r in rows] == [
            (r["source_seed"], r["trial"]) for r in ref
        ]
        key = "chosen_" if method == "tuned" else "test_"
        curve.append(
            dict(
                seed=seed,
                method=method,
                weighted=avg(rows, key + "weighted"),
                fixed=avg(rows, key + "fixed"),
                pooled=avg(rows, key + "pooled"),
                **paired(
                    [float(v[key + "weighted"]) for v in rows],
                    [float(v["test_weighted"]) for v in ref],
                ),
            )
        )
save("selection_summary.csv", dist)
save("curve_summary.csv", curve)
print("main", len(fit), "splits", len(seeds), "sources")
if (out / "four.csv").is_file():
    four = read("four.csv")
    rows = []
    for arm in dict.fromkeys(v["arm"] for v in four):
        sub = [r for r in four if r["arm"] == arm]
        ref = [r for r in four if r["arm"] == "cap50"]
        assert [v["draw"] for v in ref] == [v["draw"] for v in sub]
        for r in sub:
            assert (
                abs(
                    sum(
                        float(r[k]) * w
                        for k, w in zip(("des", "dcs", "mmd", "css"), (0.25, 0.25, 0.3, 0.2))
                    )
                    - float(r["total"])
                )
                < 1e-10
            )
        pair = paired(
            [float(r["total"]) for r in sub], [float(r["total"]) for r in ref], lower=False
        )
        rows.append(
            dict(
                arm=arm,
                n=len(sub),
                **{k: avg(sub, k) for k in ["des", "dcs", "mmd", "css", "total"]},
                **pair,
                beat_copy=sum(float(r["total"]) > 50 for r in sub),
            )
        )
    save("four_summary.csv", rows)
    print("scores", len(ref), "draws", Counter(r["selected"] for r in ref))
    for r in rows:
        print(
            r["arm"],
            *(round(r[k], 5) for k in ["des", "dcs", "mmd", "css", "total", "improvement"]),
            r["win"],
            r["tie"],
            r["loss"],
        )
