"""Compress the KV cache of every kvc-*.pt dump with Zstd and LZMA and compare
storage variants, then summarize each model and all models.

Each head tensor is [tokens, channels]. A storage variant is a layout plus a
shuffle:
  layout  row     = token-major   (one token's channels stored contiguously)
          column  = channel-major (one channel's tokens stored contiguously)
  shuffle plain   = bytes as stored in memory
          byte    = byte-plane shuffle: byte 0 of every value, then byte 1, ...

Usage: python kvc_compress_all.py [--zstd-level N] [--lzma-preset N] [--charts-only]
  --zstd-level   Zstd level (default 3, the zstd default)
  --lzma-preset  LZMA/xz preset (default 6, the xz default)
  --charts-only  redo summaries and charts from existing results (no compression)

Output (results = results-zstd<N>-xz<N>):
  results/<model>/kv_split/        raw files  L<layer>_H<head>_<kind>_<layout>_<shuffle>.bin
  results/<model>/kv_compressed/   .zst and .xz of every raw file
  results/<model>/results.csv      sizes of every file
  results/<model>/summary.md       per-model summary
  results/<model>/chart.png        per-model chart
  results/overall_*                cross-model summary, CSV and charts

Layers without a KV cache (linear-attention, shared/dummy layers) are skipped.
"""
import argparse
import csv
import glob
import json
import lzma
import os
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import zstandard

parser = argparse.ArgumentParser(description="Compress KV cache dumps with Zstd and LZMA.")
parser.add_argument("--zstd-level", type=int, default=3)
parser.add_argument("--lzma-preset", type=int, default=6)
parser.add_argument("--charts-only", action="store_true")
ARGS = parser.parse_args()

ZSTD_LEVEL = ARGS.zstd_level
LZMA_PRESET = ARGS.lzma_preset
OUT_DIR = f"results-zstd{ZSTD_LEVEL}-xz{LZMA_PRESET}"

KINDS = ["key", "value"]
ALGOS = ["zstd", "lzma"]
LAYOUTS = ["row", "column"]
ALL_SHUFFLES = ["plain", "byte"]
LAYOUT_LABEL = {"row": "per token (row)", "column": "per channel (column)"}
SHUFFLE_LABEL = {"plain": "no shuffle", "byte": "byte shuffle"}
SHUFFLE_COLORS = {"plain": "#257de0", "byte": "#f47230"}                    # color = shuffle
LINE_STYLES = {"row": "-", "column": "--"}                                   # line style = layout
HATCHES = {"row": "", "column": "///"}                                       # bar hatch = layout
FULL_ATTN_SHADE = "#efefef"
NOTE_COLOR = "#666666"

# dumps to ignore: kvc-llama2.pt duplicates kvc-Llama-2-7b-hf.pt
SKIP_MODELS = {"llama2"}

# reinterpret bits as integers so bfloat16 can be dumped with numpy
INT_VIEW = {2: torch.int16, 4: torch.int32}


def model_name(path):
    return os.path.basename(path).removeprefix("kvc-").removesuffix(".pt")


def to_bytes(t):
    """Raw bytes of a 2-D tensor, exactly as stored in memory."""
    t = t.contiguous()
    return t.view(INT_VIEW[t.element_size()]).numpy().tobytes()


def layer_type(layer):
    if "SlidingWindow" in type(layer).__name__:
        return "sliding"
    return "full"


def has_kv(layer):
    return isinstance(getattr(layer, "keys", None), torch.Tensor)


# ---------------------------------------------------------------- shuffles
def byte_shuffle(raw, itemsize):
    """[v0b0 v0b1 v1b0 v1b1 ...] -> [v0b0 v1b0 ... v0b1 v1b1 ...]"""
    values = np.frombuffer(raw, np.uint8).reshape(-1, itemsize)
    return values.T.tobytes()


def byte_unshuffle(data, itemsize):
    planes = np.frombuffer(data, np.uint8).reshape(itemsize, -1)
    return planes.T.tobytes()


def shuffle(raw, kind, itemsize):
    if kind == "byte":
        return byte_shuffle(raw, itemsize)
    return raw


def check_shuffles():
    """The shuffle must be lossless."""
    raw = np.random.default_rng(0).integers(0, 256, 124 * 128 * 2, dtype=np.uint8).tobytes()
    for itemsize in [2, 4]:
        assert byte_unshuffle(byte_shuffle(raw, itemsize), itemsize) == raw


# ---------------------------------------------------------------- compress
def compress_model(path):
    name = model_name(path)
    raw_dir = f"{OUT_DIR}/{name}/kv_split"
    comp_dir = f"{OUT_DIR}/{name}/kv_compressed"
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(comp_dir, exist_ok=True)

    cache = torch.load(path, map_location="cpu", weights_only=False)
    zstd = zstandard.ZstdCompressor(level=ZSTD_LEVEL)

    rows = []
    for layer_id, layer in enumerate(cache.layers):
        if not has_kv(layer):
            continue
        for kind, tensor in [("key", layer.keys), ("value", layer.values)]:
            itemsize = tensor.element_size()
            for head_id in range(tensor.shape[1]):
                data = tensor[0, head_id]  # [tokens, channels]
                layouts = {"row": to_bytes(data), "column": to_bytes(data.T)}
                for layout, layout_bytes in layouts.items():
                    for shuffle_kind in ALL_SHUFFLES:
                        raw = shuffle(layout_bytes, shuffle_kind, itemsize)
                        file = f"L{layer_id:02d}_H{head_id:02d}_{kind}_{layout}_{shuffle_kind}"
                        zst = zstd.compress(raw)
                        xz = lzma.compress(raw, preset=LZMA_PRESET)
                        for folder, ext, content in [(raw_dir, ".bin", raw),
                                                     (comp_dir, ".bin.zst", zst),
                                                     (comp_dir, ".bin.xz", xz)]:
                            with open(f"{folder}/{file}{ext}", "wb") as f:
                                f.write(content)
                        rows.append({
                            "model": name, "layer": layer_id, "layer_type": layer_type(layer),
                            "head": head_id, "kind": kind, "layout": layout,
                            "shuffle": shuffle_kind,
                            "tokens": data.shape[0], "channels": data.shape[1],
                            "dtype": str(data.dtype).removeprefix("torch."),
                            "raw": len(raw), "zstd": len(zst), "lzma": len(xz),
                        })

    info = {
        "model": name,
        "layers": len(cache.layers),
        "kv_layers": len({r["layer"] for r in rows}),
        "skipped": sorted({type(l).__name__ for l in cache.layers if not has_kv(l)}),
        "hybrid": len({r["layer_type"] for r in rows}) > 1,
        # (layer type, KV heads, tokens, channels) for each distinct head shape
        "shapes": sorted({(layer_type(l), l.keys.shape[1], l.keys.shape[2], l.keys.shape[3])
                          for l in cache.layers if has_kv(l)}),
        "dtype": rows[0]["dtype"],
    }

    write_csv(f"{OUT_DIR}/{name}/results.csv", rows)
    with open(f"{OUT_DIR}/{name}/info.json", "w") as f:
        json.dump(info, f, indent=1)
    print(f"done {name}: {len(rows)} files")
    return info, rows


def load_model(name):
    """Reload a compressed model's results (for --charts-only)."""
    with open(f"{OUT_DIR}/{name}/info.json") as f:
        info = json.load(f)
    with open(f"{OUT_DIR}/{name}/results.csv") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r.setdefault("shuffle", "plain")  # results made before shuffles existed
        for key in ["layer", "head", "tokens", "channels", "raw", "zstd", "lzma"]:
            r[key] = int(r[key])
    return info, rows


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------- helpers
def select(rows, **filters):
    return [r for r in rows if all(r[k] == v for k, v in filters.items())]


def ratio(rows, algo):
    """Aggregate compression ratio = total raw bytes / total compressed bytes."""
    return sum(r["raw"] for r in rows) / sum(r[algo] for r in rows)


def shuffles_in(rows):
    present = {r["shuffle"] for r in rows}
    return [s for s in ALL_SHUFFLES if s in present]


def variants(shuffles):
    return [(layout, s) for layout in LAYOUTS for s in shuffles]


def variant_label(layout, shuffle_kind):
    return f"{layout} / {shuffle_kind}"


def describe_shapes(info):
    parts = []
    for t, heads, tokens, channels in info["shapes"]:
        prefix = f"{t}: " if info["hybrid"] else ""
        parts.append(f"{prefix}{heads} KV heads x {tokens} tokens x {channels} channels")
    return "; ".join(parts)


def single_token(info):
    return all(s[2] < 2 for s in info["shapes"])


# ---------------------------------------------------------------- per model
def model_summary(info, rows):
    name = info["model"]
    shuffles = shuffles_in(rows)
    kv_layers = sorted({r["layer"] for r in rows})
    lines = [f"# KV cache compression summary: {name}", "",
             f"- Source: `kvc-{name}.pt`, dtype {info['dtype']}",
             f"- Layers: {info['layers']} total, {info['kv_layers']} with KV cache"
             + (f" (skipped: {', '.join(info['skipped'])})" if info["skipped"] else ""),
             f"- Per head: {describe_shapes(info)}",
             f"- Zstd level {ZSTD_LEVEL}, LZMA (xz) preset {LZMA_PRESET}",
             "- Layout: row = per token (token-major), column = per channel (channel-major)",
             f"- Shuffle: {', '.join(shuffles)} (plain = no shuffle)",
             "- Ratio = raw bytes / compressed bytes (higher is better)", "",
             "## Overall", "",
             "| Tensor | Layout | Shuffle | Zstd ratio | LZMA ratio |", "|---|---|---|---|---|"]
    for kind in KINDS:
        for layout, s in variants(shuffles):
            sel = select(rows, kind=kind, layout=layout, shuffle=s)
            lines.append(f"| {kind} | {layout} | {s} | {ratio(sel, 'zstd'):.3f} | {ratio(sel, 'lzma'):.3f} |")

    if info["hybrid"]:
        lines += ["", "## By layer type", "",
                  "| Layer type | Tensor | Layout | Shuffle | Zstd ratio | LZMA ratio |",
                  "|---|---|---|---|---|---|"]
        for t in ["sliding", "full"]:
            for kind in KINDS:
                for layout, s in variants(shuffles):
                    sel = select(rows, layer_type=t, kind=kind, layout=layout, shuffle=s)
                    lines.append(f"| {t} | {kind} | {layout} | {s} | "
                                 f"{ratio(sel, 'zstd'):.3f} | {ratio(sel, 'lzma'):.3f} |")

    columns = [(algo, layout, s) for algo in ALGOS for layout, s in variants(shuffles)]
    for kind in KINDS:
        lines += ["", f"## Per layer: {kind}", "",
                  "| Layer | Type | " + " | ".join(f"{a} {l} {s}" for a, l, s in columns) + " |",
                  "|---" * (len(columns) + 2) + "|"]
        for layer_id in kv_layers:
            cells = [str(layer_id), select(rows, layer=layer_id)[0]["layer_type"]]
            for algo, layout, s in columns:
                sel = select(rows, layer=layer_id, kind=kind, layout=layout, shuffle=s)
                cells.append(f"{ratio(sel, algo):.3f}")
            lines.append("| " + " | ".join(cells) + " |")

    with open(f"{OUT_DIR}/{name}/summary.md", "w") as f:
        f.write("\n".join(lines) + "\n")


def robust_limits(values):
    """Y-limits that ignore extreme outliers (they are drawn at the edge)."""
    q1, q3 = np.percentile(values, [25, 75])
    spread = max(q3 - q1, 0.02)
    lo = max(min(values), q1 - 6 * spread)
    hi = min(max(values), q3 + 6 * spread)
    pad = (hi - lo) * 0.08
    return lo - pad, hi + pad


def bar_group(ax, x, values_by_variant, width):
    """Draw one bar per variant around each x; color = shuffle, hatch = layout."""
    n = len(values_by_variant)
    for i, ((layout, s), values) in enumerate(values_by_variant.items()):
        offset = (i - (n - 1) / 2) * width
        ax.bar(x + offset, values, width * 0.92, color=SHUFFLE_COLORS[s],
               hatch=HATCHES[layout], edgecolor="white", linewidth=0,
               label=f"{LAYOUT_LABEL[layout]}, {SHUFFLE_LABEL[s]}")


def model_chart(info, rows):
    name = info["model"]
    shuffles = shuffles_in(rows)
    kv_layers = sorted({r["layer"] for r in rows})
    full_layers = sorted({r["layer"] for r in select(rows, layer_type="full")})

    fig = plt.figure(figsize=(13, 12))
    grid = fig.add_gridspec(3, 2, height_ratios=[1.1, 1, 1])

    # (top) overall ratio per tensor/compressor, one bar per variant
    ax = fig.add_subplot(grid[0, :])
    groups = [(kind, algo) for kind in KINDS for algo in ALGOS]
    x = np.arange(len(groups))
    values = {v: [ratio(select(rows, kind=k, layout=v[0], shuffle=v[1]), a) for k, a in groups]
              for v in variants(shuffles)}
    bar_group(ax, x, values, width=0.8 / len(values))
    ax.set_xticks(x, [f"{kind} / {algo}" for kind, algo in groups])
    ax.axhline(1.0, color=NOTE_COLOR, linewidth=0.8)
    heights = [v for vs in values.values() for v in vs]
    bottom = min(1.0, min(heights) - 0.02)
    ax.set_ylim(bottom, max(heights) + 0.1 * (max(heights) - bottom))
    ax.set_ylabel("Compression ratio")
    ax.set_title(f"Overall ({info['kv_layers']} KV layers, all heads)")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    # (bottom) per layer: rows = compressor, columns = key/value
    series = {}
    for kind in KINDS:
        for algo in ALGOS:
            for layout, s in variants(shuffles):
                series[kind, algo, layout, s] = np.array([
                    ratio(select(rows, layer=l, kind=kind, layout=layout, shuffle=s), algo)
                    for l in kv_layers])
    ylim = robust_limits(np.concatenate(list(series.values())))

    off_scale = set()
    first = None
    for i, algo in enumerate(ALGOS):
        for j, kind in enumerate(KINDS):
            ax = fig.add_subplot(grid[1 + i, j], sharey=first, sharex=first)
            first = first or ax
            if info["hybrid"]:
                for l in full_layers:
                    ax.axvspan(l - 0.5, l + 0.5, color=FULL_ATTN_SHADE, zorder=0)
            for layout, s in variants(shuffles):
                y = series[kind, algo, layout, s]
                ax.plot(kv_layers, np.clip(y, *ylim), LINE_STYLES[layout],
                        color=SHUFFLE_COLORS[s], linewidth=1.8)
                for l, v in zip(kv_layers, y):
                    if v > ylim[1] or v < ylim[0]:
                        marker = "^" if v > ylim[1] else "v"
                        ax.plot(l, np.clip(v, *ylim), marker, color=SHUFFLE_COLORS[s], markersize=7)
                        off_scale.add(f"{kind} L{l}")
            ax.set_ylim(*ylim)
            ax.set_title(f"{kind.capitalize()} / {algo}, per layer")
            ax.grid(alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
            if j == 0:
                ax.set_ylabel("Compression ratio")
            if i == len(ALGOS) - 1:
                ax.set_xlabel("Layer")

    notes = [f"Ratio = raw / compressed; zstd -{ZSTD_LEVEL}, xz -{LZMA_PRESET}; dtype {info['dtype']}. "
             "Per-layer lines: color = shuffle, solid = row, dashed = column."]
    if info["hybrid"]:
        notes.append("Gray bands = full-attention layers.")
    if single_token(info):
        notes.append("Only 1 token cached: row and column files are identical.")
    if off_scale:
        notes.append("Off-scale (triangles): " + ", ".join(sorted(off_scale)) + ".")
    fig.text(0.5, 0.01, " ".join(notes), ha="center", fontsize=9, color=NOTE_COLOR, wrap=True)
    fig.suptitle(f"{name} KV cache: Zstd vs LZMA by layout and shuffle")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(f"{OUT_DIR}/{name}/chart.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- overall
def col(kind, algo, layout, shuffle_kind):
    return f"{kind}_{algo}_{layout}_{shuffle_kind}"


def overall_table(infos, all_rows, shuffles):
    table = []
    for info in infos:
        rows = select(all_rows, model=info["model"])
        plain_row = select(rows, layout="row", shuffle="plain")
        entry = {"model": info["model"], "dtype": info["dtype"],
                 "kv_layers": info["kv_layers"], "raw_bytes": sum(r["raw"] for r in plain_row)}
        for kind in KINDS:
            for algo in ALGOS:
                for layout, s in variants(shuffles):
                    sel = select(rows, kind=kind, layout=layout, shuffle=s)
                    entry[col(kind, algo, layout, s)] = round(ratio(sel, algo), 4)
        table.append(entry)
    return table


def gain(entry, a, b):
    """% by which ratio column a beats ratio column b."""
    return (entry[a] / entry[b] - 1) * 100


def overall_summary(infos, table, shuffles):
    lines = ["# KV cache compression: all models", "",
             f"- Zstd level {ZSTD_LEVEL}, LZMA (xz) preset {LZMA_PRESET}; "
             "ratio = raw / compressed (higher is better)",
             "- Layout: row = per token (token-major), column = per channel (channel-major)",
             f"- Shuffle: {', '.join(shuffles)} (plain = no shuffle)",
             "- Per-model details: `<model>/summary.md` and `<model>/chart.png`",
             "- Interpretation: see [findings.md](findings.md)", "",
             "## Models", "",
             "| Model | dtype | KV layers / total | Per head shape | Skipped layers |",
             "|---|---|---|---|---|"]
    for info in infos:
        lines.append(f"| {info['model']} | {info['dtype']} | {info['kv_layers']} / {info['layers']} "
                     f"| {describe_shapes(info)} | {', '.join(info['skipped']) or '-'} |")

    vs = variants(shuffles)
    for kind in KINDS:
        for algo in ALGOS:
            lines += ["", f"## {kind.capitalize()} / {algo} compression ratio", "",
                      "| Model | " + " | ".join(variant_label(*v) for v in vs) + " | Best |",
                      "|---" * (len(vs) + 2) + "|"]
            for e in table:
                cells = {variant_label(*v): e[col(kind, algo, *v)] for v in vs}
                best = max(cells, key=cells.get)
                lines.append(f"| {e['model']} | " + " | ".join(f"{v:.3f}" for v in cells.values())
                             + f" | {best} |")

    lines += ["", "## Best variant per model", "",
              "| Model | Tensor | Best overall | Ratio | vs plain row, same compressor |",
              "|---|---|---|---|---|"]
    for e in table:
        for kind in KINDS:
            options = {(algo, *v): e[col(kind, algo, *v)] for algo in ALGOS for v in vs}
            algo, layout, s = max(options, key=options.get)
            base = col(kind, algo, "row", "plain")
            lines.append(f"| {e['model']} | {kind} | {algo} {layout} {s} | {options[algo, layout, s]:.3f} "
                         f"| {gain(e, col(kind, algo, layout, s), base):+.2f}% |")

    lines += ["", "![ratios](overall_ratio.png)", ""]
    if len(shuffles) > 1:
        lines += ["![shuffle gain](overall_shuffle_gain.png)", ""]
    lines += ["![layout gain](overall_layout_gain.png)"]
    with open(f"{OUT_DIR}/overall_summary.md", "w") as f:
        f.write("\n".join(lines) + "\n")


def overall_ratio_chart(table, excluded, shuffles):
    """2x2 grid (key/value x zstd/lzma); bars per model and variant."""
    models = [e["model"] for e in table]
    x = np.arange(len(models))
    vs = variants(shuffles)
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), sharex=True, sharey=True)
    for i, kind in enumerate(KINDS):
        for j, algo in enumerate(ALGOS):
            ax = axes[i, j]
            values = {v: [e[col(kind, algo, *v)] for e in table] for v in vs}
            bar_group(ax, x, values, width=0.84 / len(vs))
            ax.set_title(f"{kind.capitalize()} / {algo}")
            ax.grid(axis="y", alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xticks(x, models, rotation=30, ha="right")
        axes[i, 0].set_ylabel("Compression ratio")
    top = max(e[col(k, a, *v)] for e in table for k in KINDS for a in ALGOS for v in vs)
    axes[0, 0].set_ylim(1.0, 1.0 + (top - 1.0) * 1.05)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=len(vs),
               bbox_to_anchor=(0.5, 0.965), fontsize=9)
    fig.suptitle("KV cache compression ratio by model, layout and shuffle")
    note = f"Ratio = raw / compressed; zstd -{ZSTD_LEVEL}, xz -{LZMA_PRESET}. Hatched = per channel (column)."
    if excluded:
        note += f" Not shown: {', '.join(excluded)} (see overall_summary.md)."
    fig.text(0.5, 0.01, note, ha="center", fontsize=9, color=NOTE_COLOR)
    fig.tight_layout(rect=(0, 0.03, 1, 0.925))
    fig.savefig(f"{OUT_DIR}/overall_ratio.png", dpi=150)
    plt.close(fig)


def dot_chart(table, points, title, xlabel, path, note):
    """2x2 dot plot (key/value x zstd/lzma), one row per model.

    points: list of (label, color, marker, fn(entry, kind, algo) -> % value)
    """
    models = [e["model"] for e in table]
    y = np.arange(len(models))
    offsets = np.linspace(-0.25, 0.25, len(points)) if len(points) > 1 else [0]
    fig, axes = plt.subplots(2, 2, figsize=(13, 0.9 * len(models) + 3), sharey=True, sharex=True)
    for i, kind in enumerate(KINDS):
        for j, algo in enumerate(ALGOS):
            ax = axes[i, j]
            ax.axvline(0, color=NOTE_COLOR, linewidth=1)
            for (label, color, marker, fn), offset in zip(points, offsets):
                ax.scatter([fn(e, kind, algo) for e in table], y + offset, s=55, color=color,
                           marker=marker, edgecolor="white", linewidth=1.2, zorder=3, label=label)
            ax.set_title(f"{kind.capitalize()} / {algo}")
            ax.grid(axis="x", alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
            if i == 1:
                ax.set_xlabel(xlabel)
        axes[i, 0].set_yticks(y, models)
    axes[0, 0].invert_yaxis()
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=len(points),
               bbox_to_anchor=(0.5, 0.95), fontsize=9)
    fig.suptitle(title)
    fig.text(0.5, 0.01, note, ha="center", fontsize=9, color=NOTE_COLOR)
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def overall_shuffle_chart(table, excluded, shuffles):
    markers = {"row": "o", "column": "s"}
    points = [(f"{SHUFFLE_LABEL[s]}, {LAYOUT_LABEL[layout]}", SHUFFLE_COLORS[s], markers[layout],
               lambda e, k, a, s=s, layout=layout: gain(e, col(k, a, layout, s), col(k, a, layout, "plain")))
              for layout in LAYOUTS for s in shuffles if s != "plain"]
    note = "Gain = shuffled ratio / unshuffled ratio (same layout) - 1."
    if excluded:
        note += f" Not shown: {', '.join(excluded)}."
    dot_chart(table, points, "Shuffle gain over no shuffle: right of 0 = shuffle compresses better",
              "Ratio change vs no shuffle, %", f"{OUT_DIR}/overall_shuffle_gain.png", note)


def overall_layout_chart(table, excluded, shuffles):
    points = [(SHUFFLE_LABEL[s], SHUFFLE_COLORS[s], "o",
               lambda e, k, a, s=s: gain(e, col(k, a, "column", s), col(k, a, "row", s)))
              for s in shuffles]
    note = "Gain = column ratio / row ratio (same shuffle) - 1."
    if excluded:
        note += f" Not shown: {', '.join(excluded)}."
    dot_chart(table, points, "Per-channel vs per-token layout: right of 0 = column compresses better",
              "Column vs row ratio, %", f"{OUT_DIR}/overall_layout_gain.png", note)


# ---------------------------------------------------------------- main
def main():
    check_shuffles()
    paths = [p for p in glob.glob("kvc*.pt") if model_name(p) not in SKIP_MODELS]
    paths.sort(key=lambda p: os.path.getsize(p), reverse=True)
    if ARGS.charts_only:
        results = [load_model(model_name(p)) for p in paths]
    else:
        with Pool(min(len(paths), os.cpu_count())) as pool:
            results = pool.map(compress_model, paths)
    results.sort(key=lambda r: r[0]["model"].lower())

    infos = [info for info, _ in results]
    all_rows = [row for _, rows in results for row in rows]
    shuffles = shuffles_in(all_rows)
    for info, rows in results:
        model_summary(info, rows)
        model_chart(info, rows)

    table = overall_table(infos, all_rows, shuffles)
    write_csv(f"{OUT_DIR}/overall_results.csv", table)
    overall_summary(infos, table, shuffles)

    # a cache with a single token cannot show a row/column difference
    excluded = [i["model"] for i in infos if single_token(i)]
    charted = [e for e in table if e["model"] not in excluded]
    overall_ratio_chart(charted, excluded, shuffles)
    if len(shuffles) > 1:
        overall_shuffle_chart(charted, excluded, shuffles)
    overall_layout_chart(charted, excluded, shuffles)
    print(open(f"{OUT_DIR}/overall_summary.md").read())


if __name__ == "__main__":
    main()
