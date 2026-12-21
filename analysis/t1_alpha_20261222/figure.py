"""Produce the optional standalone Chinese slide figure from summary CSVs."""

import csv
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import matplotlib.ticker as tick
from matplotlib.lines import Line2D

p = Path(sys.argv[1])
out = Path(sys.argv[2])


def read(file):
    with (p / file).open(encoding="utf-8-sig") as h:
        return list(csv.DictReader(h))


curve = {r["method"]: float(r["weighted"]) for r in read("curve_summary.csv") if r["seed"] == "all"}
four = {r["arm"]: r for r in read("four_summary.csv")}
font = Path(os.getenv("CN_FONT", "/System/Library/Fonts/Hiragino Sans GB.ttc"))
fm.fontManager.addfont(str(font))
fp = fm.FontProperties(fname=str(font))
plt.rcParams.update(
    {
        "font.weight": 300,
        "axes.labelweight": 300,
        "font.family": [fp.get_name(), "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 14,
        "axes.linewidth": 0,
    }
)
navy = "#122C40"
muted = "#496276"
grid = "#DCE5EB"
blue = "#135BC5"
teal = "#057D75"
rust = "#B84423"
plt.rcParams.update(
    {"text.color": navy, "axes.labelcolor": muted, "xtick.color": muted, "ytick.color": muted}
)
fig = plt.figure(figsize=(15, 8.44), facecolor="white")


def text(x, y, t, size, color=navy, **kw):
    fig.text(x, y, t, va="center", fontsize=size, color=color, **kw)


def rule(x, x2, y, y2):
    fig.add_artist(Line2D((x, x2), (y, y2), transform=fig.transFigure, color=grid, linewidth=1.1))


text(0.048, 0.932, "T1    /    E10.5 分组回测", 15, blue)
text(0.048, 0.85, "放宽上限后，群均值误差趋稳，四项总分仍低于复制", 28)
rule(0.048, 0.954, 0.786, 0.786)
rule(0.515, 0.515, 0.205, 0.74)
text(0.048, 0.725, "不同对称上限下的群均值误差", 19)
text(0.048, 0.665, "相对直接复制的加权 RMSE 降幅，越高越好", 13, muted)
text(0.548, 0.725, "对称上限 0.50 时，各指标对总分的影响", 18.3)
text(0.548, 0.665, "相对复制的加权分差，右侧为加分，左侧为减分", 13, muted)
ax = fig.add_axes([0.105, 0.297, 0.377, 0.298])
x = [i / 20 for i in range(13)]
y = [100 * (1 - curve[f"{h:.2f}"] / curve["0.00"]) for h in x]
ax.set_xlim(-0.01, 0.61)
ax.set_ylim(-0.035, 1.025)
ax.set_xticks(x[::2], ["0"] + [f"{h:.1f}" for h in x[2::2]])
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.yaxis.set_major_formatter(tick.FuncFormatter(lambda v, _: f"{v:g}%"))
ax.tick_params(axis="both", length=0, pad=8, labelsize=12)
ax.grid(axis="y", color=grid, zorder=0)
ax.axvspan(0.5, 0.61, color=blue, alpha=0.06, lw=0)
ax.plot(x, y, "o-", color=blue, lw=2.7, ms=5, zorder=3)
ax.scatter([0.5], [y[10]], s=85, color=blue, zorder=5)
for j, dx, dy in [(5, -3, 16), (10, 0, 17)]:
    ax.annotate(
        f"{y[j]:.3f}%",
        xy=(x[j], y[j]),
        xytext=(dx, dy),
        textcoords="offset points",
        color=blue,
        fontsize=13,
        ha="center",
    )
ax.set_xlabel("α 的对称上限", fontsize=13, labelpad=12)
ax2 = fig.add_axes([0.663, 0.275, 0.29, 0.34])
labels = ["差异基因  DES", "变化方向  DCS", "细胞分布  MMD", "基因对关系  CSS", "总分变化"]
score = four["cap50"]
z = [
    (float(score[k]) - 50) * w
    for k, w in zip(["des", "dcs", "mmd", "css"], [0.25, 0.25, 0.30, 0.20])
]
z = z + [sum(z)]
assert abs(z[-1] + 50 - float(score["total"])) < 1e-7
ax2.set_xlim(-3.75, 1.7)
ax2.set_ylim(4.5, -0.55)
ax2.axvline(0, c=muted, lw=1.2)
ax2.axhline(3.52, c=grid, lw=1)
ax2.set_yticks(range(5), labels)
ax2.set_xticks([])
ax2.tick_params(length=0, pad=7, labelsize=13)
for i, v in enumerate(z):
    color = navy if i == 4 else teal if v > 0 else rust
    ax2.barh(i, v, height=0.43, color=color)
    ax2.text(
        v + (0.09 if v > 0 else -0.09),
        i,
        f"{v:+.2f}",
        ha="left" if v > 0 else "right",
        va="center",
        color=color,
        fontsize=13,
    )
text(
    0.548,
    0.219,
    "直接复制  50.00 分     →     对称上限 0.50    " + format(float(score["total"]), ".2f") + " 分",
    15,
    blue,
)
rule(0.048, 0.954, 0.162, 0.162)
text(
    0.048,
    0.110,
    "左图将 E10.5 随机分为三份，重复 20 次，各用 4 批来源细胞复核。右图采用 9 批本地评分对照，复制基准为 50 分。",
    12.6,
    muted,
)
text(
    0.048,
    0.059,
    "两项实验均在 E10.5 内分开估计、选参和检验。重复抽样共用同一阶段的数据，无法确定 E12.5 的最佳上限。",
    12.6,
    muted,
)
fig.savefig(out, dpi=160)
if len(sys.argv) > 3:
    fig.savefig(sys.argv[3], dpi=75)
