"""Verify the course handoff without downloads, API keys, or extra Python packages."""
from collections import defaultdict
import csv
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import re
from statistics import fmean
from xml.etree import ElementTree as ET
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TALK = ROOT / "docs/t1-team/final-20261222"


def rows(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def need(condition, msg):
    if not condition:
        raise ValueError(msg)


def close(actual, expected, tol=1e-8):
    if not math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=tol):
        raise ValueError(f"Mismatch: {actual} vs {expected}")


def official():
    scores = json.loads((HERE / "receipts.json").read_text(encoding="utf-8"))
    reference = ROOT / "experiments/t1-e125-20261126/official/comparison.json"
    raw = json.loads(reference.read_text(encoding="utf-8"))["metrics"]
    weights = [0.25, 0.25, 0.30, 0.20]
    for entry in scores["official"]:
        name = entry["name"]
        for key, val in zip(scores["names"], entry["values"], strict=True):
            close(val, raw[key][name])
        close(sum(w * v for w, v in zip(weights, entry["values"], strict=True)), entry["total"], 0.00011)
        close(entry["total"], raw["headline"][name])
    c, d = scores["official"]
    close(d["total"] - c["total"], 0.7429)
    for i, w in enumerate(weights):
        close(w * (d["values"][i] - c["values"][i]), scores["contribution"][i])
    print("Official T1:test K12: 68.7773 -> 69.5202 (+0.7429)")


def grid():
    by_setting = defaultdict(list)
    keys = ("window", "mode", "d", "k")
    raw = rows("grid/errors_by_draw.csv")
    for row in raw:
        by_setting[tuple(row[k] for k in keys)].append(row)
    summary = {tuple(v[k] for k in keys): v for v in rows("grid/summary.csv")}
    need(len(summary) == len(by_setting) == 90 and len(raw) == 1080, "Incomplete grid")
    for key, values in by_setting.items():
        need(len(values) == len({v["batch"] for v in values}) == 12, f"Missing draw {key}")
        for metric in ("rmse", "mmd2", "cov"):
            close(fmean(float(r[metric]) for r in values), summary[key][metric])
    a, b = (("early", "fixed", "20", k) for k in ("12", "24"))
    for metric, expected in (("rmse", -0.458), ("mmd2", -1.173)):
        x, y = (float(summary[k][metric]) for k in (a, b))
        close(100 * (y / x - 1), expected, 0.0006)
        u, v = ({r["batch"]: float(r[metric]) for r in by_setting[k]} for k in (a, b))
        need(u.keys() == v.keys() and all(v[j] < u[j] for j in u), "Paired wins differ")
    s = rows("grid/external_scores.csv")
    need(len(s) == len({(r["batch"], r["d"], r["k"]) for r in s}) == 360, "Incomplete external scores")
    for r in s:
        close(sum(float(r[m])*w for m,w in zip(["des", "dcs", "mmd", "css"], [.25,.25,.30,.20])), r["total"])
    u, v = ({r["batch"]:float(r["total"]) for r in s if r["d"] == "20" and r["k"] == k}
            for k in ("12", "24"))
    need(len(u) == 12 and u.keys() == v.keys() and all(v[j] > u[j] for j in u), "External pairing")
    close(fmean(v.values()) - fmean(u.values()), 0.672964, 0.000002)
    group, = [r for r in rows("hierarchy/group_means.csv") if r["window"] == "E10" and r["group"] == "17"]
    need((group["source"],group["target"]) == ("791","2569"), "Group 17")
    for col, value in zip(["copy","K24","L100","zero100"],[.080133,.082644,.080220,.080150]):
        close(group[col], value, 0.00000051)
    print("Grid: 30 settings x 3 evaluations x 12 batches. External scores: 360. Group 17 checked.")


def calibration():
    summary = rows("calibration/summary.csv")
    for label, n, mean in (("main", 12, 47.76112), ("disjoint", 9, 47.90733)):
        raw = rows(f"calibration/{label}.csv")
        arms = {r["arm"] for r in raw}
        need(len(arms) == 18 and len(raw) == 18 * n, label)
        for arm in arms:
            values = [float(r["total"]) for r in raw if r["arm"] == arm]
            need(len(values) == n, arm)
            if arm == "upper":
                need(set(values) == {100.0}, label)
                continue
            match, = [r for r in summary if r["batch"] == label and r["arm"] == arm]
            close(fmean(values), match["total"])
            if arm == "copy":
                need(set(values) == {50.0}, label)
            if arm == "Q00":
                close(fmean(values), mean, 0.00001)
    anchors = {(r["batch"], r["draw"]):r for r in rows("calibration/anchors.csv")}
    ot = defaultdict(list)
    for r in rows("calibration/ot_raw.csv"):
        anchor = anchors[r["batch"], r["draw"]]
        score = 0
        for key, weight in (("des",25), ("dcs",25), ("mmd",30), ("css",20)):
            upper = float(anchor[key+"_ceil"])
            base = abs(upper - float(anchor[key+"_floor"]))
            gap = (float(r[key]) - upper) * (1 if key in ("mmd","css") else -1)
            score += weight * base / (base + max(0., gap))
        ot[r["batch"],r["arm"]].append(score)
    need(len(ot) == 6 and len(summary) == 40, "OT calibration")
    for (label, arm), values in ot.items():
        match, = [r for r in summary if r["batch"] == label and r["arm"] == arm]
        close(fmean(values), match["total"])
    print("CopyLast: reference scores exactly 50.00 in all 12 + 9 batches.")


def examples():
    r = json.loads((HERE / "examples.json").read_text(encoding="utf-8"))
    for day, mean in zip(("E8.5","E9.5","E10.5"),(3896,3946,2948)):
        stage = r["stages"][day]
        need(round(stage["detected"] / stage["cells"]) == mean, day)
    for k, pos, source, group, n, final in (("12",38,7855,1,1481,1.9134), ("24",7,19952,3,1282,0.8151)):
        z = r[k]
        need((z["slide_row"],z["source_row"],z["group"],z["changed"]) == (pos,source,group,n), k)
        need(sum(z["quotas"]) == 2000 and len(z["quotas"]) == int(k), k)
        close(z["cross"] / z["energy"], z["alpha"], 1e-6)
        for gene, (_, b, c, initial, scaled, value) in z["genes"].items():
            gain = max(0.8, min(1.2, 1+z["alpha"]*(c-b)/c)) if c else 1.
            close(initial * gain, scaled, 3e-6)
            close(math.log1p(z["normalization"]*math.expm1(scaled)), value, 2e-6)
            if gene == "Celf2":
                close(value, final, 0.00005)
    print("Worked examples: K24 row 7 and K12 row 38.")


def packages():
    for name in ("grid","hierarchy"):
        with ZipFile(HERE / name / "replay.zip") as archive:
            manifest = archive.read("SHA256SUMS").decode().splitlines()
            need(len(manifest) == len(archive.namelist())-1, name)
            for line in manifest:
                h, f = line.split("  ", 1)
                need(hashlib.sha256(archive.read(f)).hexdigest() == h, f)
    with ZipFile(TALK / "T1-final.pptx") as ppt, ZipFile(TALK / "T1-talk.docx") as doc:
        need(ppt.testzip() is None and doc.testzip() is None, "Damaged Office package")
        files = ppt.namelist()
        need(len([f for f in files if re.fullmatch(r"ppt/slides/slide\d+.xml",f)]) == 22, "Slide count")
        need(len([f for f in files if re.search(r"/charts/chart\d+.xml$",f)]) == 5, "Chart count")
        need(len([f for f in files if f.endswith(".xlsx")]) == 5, "Chart workbooks")
        for f in (f for f in files if f.endswith(".xlsx")):
            with ZipFile(BytesIO(ppt.read(f))) as wb:
                need(wb.testzip() is None, f)
        md = (TALK / "talk.md").read_text(encoding="utf-8").replace("**","")
        word = "".join(ET.fromstring(doc.read("word/document.xml")).itertext())
        for n in range(1,23):
            tree = ET.fromstring(ppt.read(f"ppt/notesSlides/notesSlide{n}.xml"))
            pars = ["".join(p.itertext()).strip() for p in tree.iter() if p.tag.endswith("}p")]
            need("Notes" in pars and "Sources" in pars, f"Notes missing on slide {n}")
            body = [s for s in pars[pars.index("Notes")+1:pars.index("Sources")] if s and not s.startswith("〔")]
            need(body and all(s in word and s in md for s in body), f"Script mismatch on slide {n}")
    print("Replay manifests, 22 slides, 5 editable charts, Word and Markdown speaking notes verified.")


if __name__ == "__main__":
    official()
    grid()
    calibration()
    examples()
    packages()
