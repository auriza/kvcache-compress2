"""Compare default compression levels (zstd 3, xz 6) with maximum levels
(zstd 19, xz 9) for every layout/shuffle variant, using the results of
kvc_compress_all.py.

Also measures single-thread compression speed of each setting on the raw
per-head files of two sample models (one fp16, one bf16).

Output: results-level-comparison/summary.md, ratio_change.png, speed.png
"""
import csv
import glob
import lzma
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import zstandard

DEFAULT_DIR = "results-zstd3-xz6"
MAX_DIR = "results-zstd19-xz9"
OUT_DIR = "results-level-comparison"
SPEED_MODELS = ["Llama-2-7b-hf", "Llama-3.1-8B-Instruct"]  # fp16 and bf16 samples
EXCLUDED = ["K2-Horizon-7B"]  # only 1 cached token, not comparable

KINDS = ["key", "value"]
ALGOS = ["zstd", "lzma"]
LAYOUTS = ["row", "column"]
LAYOUT_LABEL = {"row": "per token (row)", "column": "per channel (column)"}
SHUFFLES = ["plain", "byte"]
SHUFFLE_LABEL = {"plain": "no shuffle", "byte": "byte shuffle"}
SHUFFLE_COLORS = {"plain": "#257de0", "byte": "#f47230"}  # same as per-model charts
MARKERS = {"row": "o", "column": "s"}
ALGO_COLORS = {"zstd": "#00b894", "lzma": "#6a4ce2"}
NOTE_COLOR = "#666666"

SETTINGS = [  # (label, algo, compress function)
    ("zstd -3", "zstd", zstandard.ZstdCompressor(level=3).compress),
    ("zstd -19", "zstd", zstandard.ZstdCompressor(level=19).compress),
    ("xz -6", "lzma", lambda data: lzma.compress(data, preset=6)),
    ("xz -9", "lzma", lambda data: lzma.compress(data, preset=9)),
]

os.makedirs(OUT_DIR, exist_ok=True)


def load_table(folder):
    with open(f"{folder}/overall_results.csv") as f:
        return {row["model"]: row for row in csv.DictReader(f)}


def change(default, maximum, column):
    """% change of the ratio when going from the maximum to the default level."""
    return (float(default[column]) / float(maximum[column]) - 1) * 100


def measure_speed(model):
    """MB/s of each setting over all raw files of one model (single thread)."""
    files = sorted(glob.glob(f"{DEFAULT_DIR}/{model}/kv_split/*_plain.bin"))
    data = [open(f, "rb").read() for f in files]
    total_mb = sum(len(d) for d in data) / 1e6
    speeds = {}
    for label, _, compress in SETTINGS:
        start = time.perf_counter()
        for d in data:
            compress(d)
        speeds[label] = total_mb / (time.perf_counter() - start)
        print(f"{model:24s} {label:9s} {speeds[label]:7.1f} MB/s")
    return speeds


default_table = load_table(DEFAULT_DIR)
max_table = load_table(MAX_DIR)
models = [m for m in default_table if m not in EXCLUDED]
speeds = {m: measure_speed(m) for m in SPEED_MODELS}


# ---------------------------------------------------------------- summary
VARIANTS = [(layout, sh) for layout in LAYOUTS for sh in SHUFFLES]

lines = ["# Default vs maximum compression level", "",
         f"- Default: zstd level 3, xz preset 6 (`{DEFAULT_DIR}/`)",
         f"- Maximum: zstd level 19, xz preset 9 (`{MAX_DIR}/`)",
         "- Variants: layout (row = per token, column = per channel) x shuffle (plain, byte)",
         "- Ratio = raw / compressed; change = default ratio / maximum ratio - 1",
         "- Interpretation: see [findings.md](findings.md)",
         f"- Not in charts: {', '.join(EXCLUDED)} (1 cached token)"]
for kind in KINDS:
    lines += ["", f"## Zstd {kind} ratio: level 3 / level 19 (change)", "",
              "| Model | " + " | ".join(f"{l} / {sh}" for l, sh in VARIANTS) + " |",
              "|---" * (len(VARIANTS) + 1) + "|"]
    for model in default_table:
        d, m = default_table[model], max_table[model]
        cells = []
        for layout, sh in VARIANTS:
            col = f"{kind}_zstd_{layout}_{sh}"
            cells.append(f"{float(d[col]):.3f} / {float(m[col]):.3f} ({change(d, m, col):+.2f}%)")
        lines.append(f"| {model} | " + " | ".join(cells) + " |")

lzma_cols = [c for c in next(iter(default_table.values())) if "_lzma_" in c]
lzma_diff = max(abs(change(default_table[mo], max_table[mo], c)) for mo in default_table for c in lzma_cols)
lines += ["", "## LZMA ratio: preset 6 vs preset 9", "",
          ("Identical for every model, tensor, layout and shuffle. " if lzma_diff == 0 else
           f"Largest difference {lzma_diff:.3f}%; see overall_results.csv in both folders. ")
          + "Presets 6-9 only change the dictionary size (8 MiB to 64 MiB) and every "
          "per-head file is under 64 KB, so the larger dictionary is never used."]

lines += ["", "## Compression speed (single thread, MB/s of raw unshuffled data)", "",
          "| Model | " + " | ".join(label for label, _, _ in SETTINGS) + " |",
          "|---" * (len(SETTINGS) + 1) + "|"]
for model, sp in speeds.items():
    lines.append(f"| {model} | " + " | ".join(f"{sp[label]:.1f}" for label, _, _ in SETTINGS) + " |")
lines += ["", "![ratio change](ratio_change.png)", "", "![speed](speed.png)"]

with open(f"{OUT_DIR}/summary.md", "w") as f:
    f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------- ratio chart
# color = shuffle, marker = layout
y = np.arange(len(models))
offsets = np.linspace(-0.3, 0.3, len(VARIANTS))
fig, axes = plt.subplots(1, 2, figsize=(12, 0.7 * len(models) + 2.6), sharey=True, sharex=True)
for ax, kind in zip(axes, KINDS):
    ax.axvline(0, color=NOTE_COLOR, linewidth=1)
    for (layout, sh), offset in zip(VARIANTS, offsets):
        values = [change(default_table[m], max_table[m], f"{kind}_zstd_{layout}_{sh}") for m in models]
        ax.scatter(values, y + offset, s=50, color=SHUFFLE_COLORS[sh], marker=MARKERS[layout],
                   edgecolor="white", linewidth=1.2, zorder=3,
                   label=f"{LAYOUT_LABEL[layout]}, {SHUFFLE_LABEL[sh]}")
    ax.set_title(f"{kind.capitalize()} cache")
    ax.set_xlabel("Zstd ratio change, level 3 vs level 19 (%)")
    ax.grid(axis="x", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_yticks(y, models)
axes[0].invert_yaxis()
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, loc="upper center", ncol=2,
           bbox_to_anchor=(0.5, 0.95), fontsize=9)
fig.suptitle("Zstd default (3) vs maximum (19) level: right of 0 = level 3 compresses better")
fig.text(0.5, 0.01, "LZMA preset 6 vs 9 not shown: ratios are identical (files < 8 MiB dictionary). "
         f"Not shown: {', '.join(EXCLUDED)}.", ha="center", fontsize=9, color=NOTE_COLOR)
fig.tight_layout(rect=(0, 0.04, 1, 0.88))
fig.savefig(f"{OUT_DIR}/ratio_change.png", dpi=150)
plt.close(fig)


# ---------------------------------------------------------------- speed chart
fig, axes = plt.subplots(1, len(SPEED_MODELS), figsize=(11, 4.5), sharey=True)
for ax, model in zip(axes, SPEED_MODELS):
    labels = [label for label, _, _ in SETTINGS]
    values = [speeds[model][label] for label in labels]
    bars = ax.bar(labels, values, color=[ALGO_COLORS[algo] for _, algo, _ in SETTINGS], width=0.6)
    ax.bar_label(bars, fmt="%.1f", fontsize=9)
    ax.set_yscale("log")
    ax.set_title(model)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Compression speed, MB/s (log scale)")
fig.suptitle("Single-thread compression speed on per-head KV files")
fig.text(0.5, 0.01, "Speed over every per-head file of the model, both layouts; ratios do not depend on speed runs.",
         ha="center", fontsize=9, color=NOTE_COLOR)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(f"{OUT_DIR}/speed.png", dpi=150)
plt.close(fig)
print(open(f"{OUT_DIR}/summary.md").read())
