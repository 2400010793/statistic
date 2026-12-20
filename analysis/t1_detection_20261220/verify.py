"""Verify the published per-draw measurements and regenerate the discussion contrasts."""
import math
from pathlib import Path
from statistics import mean

from summary import batches, read, skill, weights

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results"


def close(left, right):
    if not math.isclose(float(left), float(right), abs_tol=1e-8, rel_tol=1e-10):
        raise ValueError(f"Mismatch: {left} vs {right}")


def main():
    raw = read(DATA / "final.csv")
    entries = {(r["batch"], int(r["draw"]), r["arm"] + "." + r["mode"]): r for r in raw}
    assert len(entries) == len(raw) == 525
    summary = read(DATA / "means.csv")
    assert len(summary) == 48
    computed = {}
    for batch, n in batches.items():
        keys = {r["key"] for r in summary if r["batch"] == batch}
        assert len(keys) == 24
        for draw in range(1, n + 1):
            panel = {k: entries[batch, draw, k] for k in keys | {"upper.base"}}
            lo, hi = panel["copy.base"], panel["upper.base"]
            assert lo["ref"] == lo["source"] and hi["upper"] == hi["source"]
            assert hi["target"] != hi["upper"]
            for k, r in panel.items():
                assert all(r[f] == lo[f] for f in ("ref", "target", "upper"))
                assert panel[r["arm"] + ".base"]["source"] == r["source"]
                total = 0.
                for metric, w in weights.items():
                    value = skill(float(r[metric]), float(lo[metric]), float(hi[metric]), metric)
                    close(value, r[metric + "_skill"])
                    total += w * value
                close(total, r["total"])
                computed[batch, draw, k] = total
            assert computed[batch, draw, "copy.base"] == 50.
            assert computed[batch, draw, "upper.base"] == 100.
            for i in ("0", "1"):
                assert panel["Q"+i+"1.base"]["source"] == panel["Q"+i+"0.base"]["source"]
            for field in ["nz_mean", "nz_sd", "p05", "p95"]:
                assert len({panel["Q01."+m][field] for m in ("mask", "pois", "random")}) == 1

    def scores(batch, key):
        return [computed[batch, d, key] for d in range(1, batches[batch] + 1)]

    for row in summary:
        b, k = row["batch"], row["key"]
        s = scores(b, k)
        close(mean(s), row["total"])
        assert len(s) == int(row["n"]) and sum(v > 50 for v in s) == int(row["above"])
        for field in list(row)[4:]:
            close(mean(float(entries[b, d, k][field]) for d in range(1, len(s)+1)), row[field])
    for row in read(DATA / "paired.csv"):
        b, left, right = row["batch"], row["left"], row["right"]
        diffs = [x-y for x, y in zip(scores(b, left), scores(b, right))]
        close(mean(diffs), row["diff"])
        close(min(diffs), row["minimum"])
        close(max(diffs), row["maximum"])
        assert sum(d > 0 for d in diffs) == int(row["wins"])
        for key, w in weights.items():
            field = key + "_skill"
            close(w * mean(float(entries[b,d,left][field]) - float(entries[b,d,right][field])
                           for d in range(1, len(diffs)+1)), row[key])
        if left in ("Q11.u20", "Q11.base", "Q11.pois", "Q01.random") and right[:3] in ("Q10", "cop", "Q01"):
            print(b, left, "-", right, f"{mean(diffs):+.4f}", f"{row['wins']}/{len(diffs)}")

    stages = {(r["stage"], r["group"]): r for r in read(DATA / "stages.csv")}
    parts = read(DATA / "breakdown.csv")
    assert len(parts) == 12
    for r in parts:
        a,b = (stages[st,r["group"]] for st in ("E9.5","E10.5"))
        p,q = float(a["share"]),float(b["share"])
        u,v = float(a["mean"]),float(b["mean"])
        assert u > v
        close((q-p)*(u+v)/2,r["composition"])
        close((v-u)*(p+q)/2,r["within"])
    mix, within = [sum(float(r[k]) for r in parts) for k in ("composition", "within")]
    close(mix + within, float(stages["E10.5","all"]["mean"])-float(stages["E9.5","all"]["mean"]))
    print(f"Composition {mix:+.2f}, within {within:+.2f}, total {mix+within:+.2f}")
    print("Verified 21 panels, 24 candidates, all 50/100 anchors and paired comparisons.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    main()
