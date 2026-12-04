"""Render measured generic/fine-tuned tiny accuracy and latency comparisons."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
reports = json.loads(
    (ROOT / "benchmarks/comparison-20261204/comparison.json").read_text(encoding="utf8")
)
reward_profile = ROOT / "benchmarks/reward-region-20261204/comparison.json"
if reward_profile.exists():
    roi_reports = json.loads(reward_profile.read_text(encoding="utf8"))["models"]
    for key, roi in roi_reports.items():
        reports[key]["full_frame_target_accuracy"]["rewards"] = roi["target_accuracy"]
        reports[key]["full_frame_latency"]["rewards"] = roi["latency"]
plt.rcParams.update(
    {
        "font.family": ["Microsoft YaHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 12,
        "text.color": "#263451",
        "axes.labelcolor": "#52617e",
        "xtick.color": "#52617e",
        "ytick.color": "#52617e",
        "axes.edgecolor": "#dfe5f2",
    }
)
fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), facecolor="#f7f9ff")
domains = ["riven", "rewards", "inventory"]
labels = ["紫卡\n352×489", "遗物奖励 ROI\n1306×102 / 980×71", "仓库\n1920×1009"]
cases = [
    ("generic-context", "通用 PP-OCRv6 tiny", "#8ba8c9"),
    ("warframe-context", "Warframe-PPOCR", "#d49bb8"),
]
x = np.arange(3)
width = 0.30
for ax in axes:
    ax.set_facecolor("#f7f9ff")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e1e6f2")
for i, (case, title, color) in enumerate(cases):
    report = reports[case]
    values = [
        100 * report["full_frame_target_accuracy"][d]["whitespace_ignored_exact"]
        for d in domains
    ]
    bars = axes[0].bar(x + (i - 0.5) * width, values, width, color=color, label=title)
    for bar, value in zip(bars, values):
        label = "100" if value == 100 else f"{value:.1f}"
        axes[0].text(
            bar.get_x() + width / 2,
            value + 2.0,
            label,
            ha="center",
            fontsize=10,
            fontweight="bold",
        )
    times = [report["full_frame_latency"][d]["median_ms"] for d in domains]
    bars = axes[1].bar(x + (i - 0.5) * width, times, width, color=color)
    for bar, value in zip(bars, times):
        axes[1].text(
            bar.get_x() + width / 2, value + 8, f"{value:.0f}", ha="center", fontsize=10
        )
axes[0].set_title(
    "场景输入 · 指定目标完全匹配", loc="left", fontsize=16, fontweight="bold", pad=20
)
axes[0].set_ylabel("忽略空白 · %")
axes[0].set_ylim(0, 113)
axes[1].set_title(
    "OCR 管线 · CPU 中位延时", loc="left", fontsize=16, fontweight="bold", pad=20
)
axes[1].set_ylabel("毫秒 · 越短越快")
axes[1].set_ylim(
    0,
    max(
        reports[c]["full_frame_latency"][d]["median_ms"]
        for c, _, _ in cases
        for d in domains
    )
    * 1.18,
)
for ax in axes:
    ax.set_xticks(x, labels)
fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="lower center",
    bbox_to_anchor=(0.5, 0.08),
    ncol=3,
    frameon=False,
    fontsize=11,
)
fig.text(
    0.06,
    0.035,
    "RapidOCR / ONNX FP32 · CPU 4线程 · 奖励仅识别固定区域 · 各场景输入重复3次 · 已见验证集，非盲测",
    fontsize=10,
    color="#748096",
)
fig.subplots_adjust(left=0.07, right=0.98, bottom=0.25, top=0.84, wspace=0.28)
out = ROOT / "docs/assets/comparison.svg"
fig.savefig(out, facecolor=fig.get_facecolor())
fig.savefig(out.with_suffix(".png"), dpi=160, facecolor=fig.get_facecolor())
out.write_text(
    "\n".join(line.rstrip() for line in out.read_text(encoding="utf8").splitlines())
    + "\n",
    encoding="utf8",
)
print(out)
