"""Verify paired alpha experiments offline using only the Python standard library."""

import csv
import sys
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import fmean

if not __debug__:
    raise SystemExit("Run without -O so consistency checks are active.")
ROOT = Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).parent / "results"


def read(file, expected):
    with (ROOT / file).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == expected, file
    return rows


def close(left, right):
    assert isclose(float(left), float(right), rel_tol=1e-10, abs_tol=1e-12), (left, right)


def check_lower():
    rows = read("lower/replays.csv", 160)
    summary = read("lower/summary.csv", 20)
    for line in summary:
        metric = line["metric"]

        def indexed(name):
            return {(r["split"], r["fold"]): float(r[metric]) for r in rows if r["method"] == name}

        ref, test = indexed("clip"), indexed(line["method"])
        assert len(ref) == len(test) == 40 and ref.keys() == test.keys()
        close(fmean(test.values()), line["mean_rmse"])
        close(100 * (1 - fmean(test.values()) / fmean(ref.values())), line["pct_reduction"])
        assert sum(test[k] < ref[k] for k in test) == int(line["fold_wins"])
    groups = read("lower/by_group.csv", 480)
    assert min(float(r["raw"]) for r in groups) >= -0.5
    print("Lower bound: 40 matched evaluations, 12 groups.")


def check_cap():
    curves = defaultdict(dict)
    for row in read("cap/curves.csv", 1360):
        curves[row["source_seed"], row["trial"]][row["limit"]] = row
    assert len(curves) == 80 and all(len(c) == 17 for c in curves.values())
    choices = read("cap/choices.csv", 240)
    for r in choices:
        c = curves[r["source_seed"], r["trial"]]
        m = r["criterion"]
        val = {k: float(v["val_" + m]) for k, v in c.items() if k != "legacy"}
        ties = [k for k, v in val.items() if v <= min(val.values()) + 1e-14]
        assert r["ties"].split(",") == ties and r["limit"] == ties[0]
        close(r["val_chosen"], min(val.values()))
        for name, field in [
            (r["limit"], "test_chosen"),
            ("0.50", "test_50"),
            ("free", "test_free"),
        ]:
            close(r[field], c[name]["test_" + m])
    for r in read("cap/selection_summary.csv", 15):
        rows = [
            c
            for c in choices
            if c["criterion"] == r["metric"] and r["seed"] in ("all", c["source_seed"])
        ]
        assert len(rows) == int(r["n"])
        assert sum("free" in c["ties"] for c in rows) == int(r["free_among_best"])
        close(fmean(float(c["test_chosen"]) for c in rows), r["test_chosen"])
        close(fmean(float(c["test_50"]) for c in rows), r["test50"])
    full = {r["limit"]: r for r in read("cap/full.csv", 17)}
    for k in range(12):
        close(full["0.50"][f"alpha_{k}"], full["free"][f"alpha_{k}"])
    print("Symmetric cap: 80 pairs and 3 validation criteria.")


def check_scores():
    weights = {"des": 0.25, "dcs": 0.25, "mmd": 0.30, "css": 0.20}
    batches = defaultdict(dict)
    for r in read("cap/four.csv", 72):
        close(sum(float(r[m]) * wt for m, wt in weights.items()), r["total"])
        batches[r["draw"]][r["arm"]] = r
    assert len(batches) == 9
    for b in batches.values():
        assert len(b) == 8
        for metric in weights:
            close(b["copy"][metric], 50)
            close(b["upper"][metric], 100)
        assert len({r["selected"] for r in b.values()}) == 1
        assert b["tuned"]["limit"] == b["tuned"]["selected"]
        for r in b.values():
            if r["limit"] == b["tuned"]["limit"]:
                close(r["total"], b["tuned"]["total"])
    for line in read("cap/four_summary.csv", 8):
        for metric in [*weights, "total"]:
            close(fmean(float(b[line["arm"]][metric]) for b in batches.values()), line[metric])
    print("Scores: 9 batches, 8 arms, 4 metrics and weighted totals.")


if __name__ == "__main__":
    check_lower()
    check_cap()
    check_scores()
