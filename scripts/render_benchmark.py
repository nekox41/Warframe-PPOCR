"""Render published numbers directly from benchmark.json; no manually entered scores."""

from pathlib import Path
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
data = json.loads(
    (ROOT / "benchmarks/results/benchmark.json").read_text(encoding="utf8")
)
order = ["riven", "rewards", "inventory"]
names = ["紫卡", "遗物奖励", "仓库"]
plt.rcParams.update(
    {
        "font.family": "Microsoft YaHei",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#d5dbe7",
        "axes.labelcolor": "#546179",
        "text.color": "#24334e",
        "xtick.color": "#67758a",
        "ytick.color": "#546179",
        "svg.fonttype": "path",
    }
)
fig, (left, right) = plt.subplots(
    1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1, 1.2]}
)
fig.patch.set_facecolor("#f8faff")
for ax in (left, right):
    ax.set_facecolor("#f8faff")
    ax.set_axisbelow(True)
    ax.grid(axis="y" if ax == left else "x", color="#e5eaf3", linewidth=0.8)
acc = [
    100 * data["full_frame_target_accuracy"][d]["whitespace_ignored_exact"]
    for d in order
]
bars = left.bar(
    names, acc, color=["#c595b9", "#8aaed0", "#aa9ac9"], width=0.52, zorder=3
)
left.set_ylim(0, 112)
left.set_yticks([0, 25, 50, 75, 100])
left.set_ylabel("目标文字完全匹配率（%）")
left.set_title("原始截图中的目标文字", loc="left", fontweight="bold", pad=24)
for bar, d, value in zip(bars, order, acc):
    m = data["full_frame_target_accuracy"][d]
    left.text(
        bar.get_x() + bar.get_width() / 2,
        value + 2,
        f"{value:.2f}%",
        ha="center",
        fontweight="bold",
        fontsize=12,
    )
    left.text(
        bar.get_x() + bar.get_width() / 2,
        8,
        f"{m['whitespace_ignored_correct']}/{m['n']}",
        ha="center",
        color="white",
        fontweight="bold",
    )
y = np.arange(3)
median = [data["full_frame_latency"][d]["median_ms"] for d in order]
p95 = [data["full_frame_latency"][d]["p95_ms"] for d in order]
right.barh(y - 0.17, median, height=0.3, color="#8da9c8", label="中位数")
right.barh(y + 0.17, p95, height=0.3, color="#d7a1bd", label="P95")
right.set_yticks(y, names)
right.invert_yaxis()
right.set_xlim(0, max(p95) * 1.23)
right.set_xlabel("毫秒 · 越短越快")
right.set_title("完整 OCR 管线 · CPU 延时", loc="left", fontweight="bold", pad=24)
right.legend(frameon=False, loc="upper right")
for i, (a, b) in enumerate(zip(median, p95)):
    right.text(a + 8, i - 0.17, f"{a:.1f}", va="center", fontsize=10)
    right.text(b + 8, i + 0.17, f"{b:.1f}", va="center", fontsize=10)
fig.text(
    0.06,
    0.035,
    "RapidOCR / ONNX FP32 · Ryzen 5 5500X3D · 4 CPU threads · 65 frames × 3 runs",
    fontsize=9,
    color="#748096",
)
fig.subplots_adjust(left=0.08, right=0.97, top=0.82, bottom=0.2, wspace=0.4)
output = ROOT / "docs/assets/benchmark.svg"
fig.savefig(output, facecolor=fig.get_facecolor())
fig.savefig(output.with_suffix(".png"), dpi=160, facecolor=fig.get_facecolor())
print(output)

svg = ROOT / "docs/assets/benchmark.svg"
svg.write_text(
    "\n".join(line.rstrip() for line in svg.read_text(encoding="utf8").splitlines())
    + "\n",
    encoding="utf8",
)
