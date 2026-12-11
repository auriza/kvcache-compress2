"""Quantize the KV cache of every kvc-*.pt dump to FP8 or Q8_0, then compress
the quantized files with Zstd, and compare size and quantization error.

Each head tensor is [tokens, channels]. Quantization and storage follow the
same direction:
  row    = per token:   scales are computed per token, data stored token-major
  column = per channel: scales are computed per channel, data stored channel-major

Quantization formats:
  fp8   FP8 E4M3 (float8_e4m3fn). One fp32 scale per token/channel,
        scale = amax / 448. File = [all scales][all fp8 values].
  q8_0  llama.cpp Q8_0. Blocks of 32 consecutive values along the stored
        direction, each with an fp16 scale d = amax / 127 and 32 int8 values.
        File = [d, q0..q31][d, q0..q31]... (llama.cpp block layout). When the
        length is not a multiple of 32 (e.g. 124 tokens per channel), the last
        block of each token/channel is shorter.

Usage: python kvc_quantize.py [--charts-only]

Output (results-quant/):
  <model>/kv_quant/        quantized files  L<layer>_H<head>_<kind>_<quant>_<layout>.bin
  <model>/kv_compressed/   .zst3 and .zst19 of every quantized file
  <model>/results.csv      sizes and errors of every file
  <model>/summary.md       per-model summary
  <model>/chart.png        per-model chart
  overall_*                cross-model summary, CSV and charts
"""
import argparse
import csv
import glob
import json
import os
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator
import numpy as np
import torch
import zstandard

parser = argparse.ArgumentParser(description="Quantize KV cache dumps and compress with Zstd.")
parser.add_argument("--charts-only", action="store_true")
ARGS = parser.parse_args()

OUT_DIR = "results-quant"
ZSTD_LEVELS = [3, 19]
SKIP_MODELS = {"llama2"}  # kvc-llama2.pt duplicates kvc-Llama-2-7b-hf.pt

KINDS = ["key", "value"]
QUANTS = ["fp8", "q8_0"]
LAYOUTS = ["row", "column"]
VARIANTS = [(q, layout) for q in QUANTS for layout in LAYOUTS]
QUANT_LABEL = {"fp8": "FP8 E4M3", "q8_0": "Q8_0"}
LAYOUT_LABEL = {"row": "per token (row)", "column": "per channel (column)"}
QUANT_COLORS = {"fp8": "#257de0", "q8_0": "#f47230"}   # color = quantization
UNQUANTIZED_COLOR = "#00b894"

# Lossless (non-quantized, no shuffle) results from kvc_compress_all.py, per zstd level
LOSSLESS_DIRS = {3: "results-zstd3-xz6", 19: "results-zstd19-xz9"}
HATCHES = {"row": "", "column": "///"}                 # bar hatch = layout
LINE_STYLES = {"row": "-", "column": "--"}             # line style = layout
MARKERS = {"row": "o", "column": "s"}                  # marker = layout
FULL_ATTN_SHADE = "#efefef"
NOTE_COLOR = "#666666"

PLAIN_NUMBER = FuncFormatter(lambda v, _: f"{v:g}")

FP8_MAX = 448.0
Q8_BLOCK = 32
INT_VIEW = {2: torch.int16, 4: torch.int32}


def model_name(path):
    return os.path.basename(path).removeprefix("kvc-").removesuffix(".pt")


def layer_type(layer):
    return "sliding" if "SlidingWindow" in type(layer).__name__ else "full"


def has_kv(layer):
    return isinstance(getattr(layer, "keys", None), torch.Tensor)


# ---------------------------------------------------------------- quantizers
# Both take x = [units, length] float32 (a unit is one token or one channel,
# stored contiguously) and return (file bytes, dequantized x).

def quantize_fp8(x):
    amax = x.abs().amax(dim=1, keepdim=True)
    scale = torch.where(amax > 0, amax / FP8_MAX, torch.ones_like(amax))
    q = (x / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    dequant = q.float() * scale
    data = scale.numpy().astype(np.float32).tobytes() + q.view(torch.uint8).numpy().tobytes()
    return data, dequant


def quantize_q8_0(x):
    units, length = x.shape
    n_blocks = -(-length // Q8_BLOCK)
    pad = n_blocks * Q8_BLOCK - length
    blocks = torch.nn.functional.pad(x, (0, pad)).reshape(units, n_blocks, Q8_BLOCK)

    amax = blocks.abs().amax(dim=2, keepdim=True)
    d = amax / 127.0
    inv_d = torch.where(d > 0, 1.0 / d, torch.zeros_like(d))
    q = (blocks * inv_d).round().clamp(-127, 127).to(torch.int8)
    d16 = d.to(torch.float16)                       # stored scale is fp16
    dequant = (q.float() * d16.float()).reshape(units, -1)[:, :length]

    # llama.cpp block layout: [d (2 bytes), 32 x int8] per block
    d_bytes = d16.view(torch.uint8).numpy().reshape(units, n_blocks, 2)
    q_bytes = q.view(torch.uint8).numpy()
    packed = np.concatenate([d_bytes, q_bytes], axis=2)   # [units, n_blocks, 34]
    if pad:  # drop the padding of each unit's last block
        full = packed[:, :-1].reshape(units, -1)
        last = packed[:, -1, :2 + Q8_BLOCK - pad]
        packed = np.concatenate([full, last], axis=1)
    return packed.tobytes(), dequant


QUANTIZERS = {"fp8": quantize_fp8, "q8_0": quantize_q8_0}


def original_bytes(t):
    t = t.contiguous()
    return t.numel() * t.element_size()


# ---------------------------------------------------------------- quantize + compress
def process_model(path):
    name = model_name(path)
    quant_dir = f"{OUT_DIR}/{name}/kv_quant"
    comp_dir = f"{OUT_DIR}/{name}/kv_compressed"
    os.makedirs(quant_dir, exist_ok=True)
    os.makedirs(comp_dir, exist_ok=True)

    cache = torch.load(path, map_location="cpu", weights_only=False)
    compressors = {lvl: zstandard.ZstdCompressor(level=lvl) for lvl in ZSTD_LEVELS}

    rows = []
    for layer_id, layer in enumerate(cache.layers):
        if not has_kv(layer):
            continue
        for kind, tensor in [("key", layer.keys), ("value", layer.values)]:
            for head_id in range(tensor.shape[1]):
                data = tensor[0, head_id]                      # [tokens, channels]
                x = data.float()
                units = {"row": x, "column": x.T.contiguous()}
                for quant, layout in VARIANTS:
                    qbytes, dequant = QUANTIZERS[quant](units[layout])
                    err = dequant - units[layout]
                    file = f"L{layer_id:02d}_H{head_id:02d}_{kind}_{quant}_{layout}"
                    with open(f"{quant_dir}/{file}.bin", "wb") as f:
                        f.write(qbytes)
                    row = {
                        "model": name, "layer": layer_id, "layer_type": layer_type(layer),
                        "head": head_id, "kind": kind, "quant": quant, "layout": layout,
                        "tokens": data.shape[0], "channels": data.shape[1],
                        "dtype": str(data.dtype).removeprefix("torch."),
                        "original": original_bytes(data), "quantized": len(qbytes),
                        "sq_err": float((err ** 2).sum()), "sq_ref": float((x ** 2).sum()),
                    }
                    for lvl, comp in compressors.items():
                        z = comp.compress(qbytes)
                        with open(f"{comp_dir}/{file}.bin.zst{lvl}", "wb") as f:
                            f.write(z)
                        row[f"zstd{lvl}"] = len(z)
                    rows.append(row)

    info = {
        "model": name,
        "layers": len(cache.layers),
        "kv_layers": len({r["layer"] for r in rows}),
        "skipped": sorted({type(l).__name__ for l in cache.layers if not has_kv(l)}),
        "hybrid": len({r["layer_type"] for r in rows}) > 1,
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
    with open(f"{OUT_DIR}/{name}/info.json") as f:
        info = json.load(f)
    with open(f"{OUT_DIR}/{name}/results.csv") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for key in ["layer", "head", "tokens", "channels", "original", "quantized"] + \
                   [f"zstd{lvl}" for lvl in ZSTD_LEVELS]:
            r[key] = int(r[key])
        for key in ["sq_err", "sq_ref"]:
            r[key] = float(r[key])
    return info, rows


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------- metrics
def select(rows, **filters):
    return [r for r in rows if all(r[k] == v for k, v in filters.items())]


def ratio(rows, size):
    """Original bytes / bytes of `size` ("quantized", "zstd3" or "zstd19")."""
    return sum(r["original"] for r in rows) / sum(r[size] for r in rows)


def zstd_gain(rows, lvl):
    """How much Zstd shrinks the quantized file: quantized / compressed."""
    return sum(r["quantized"] for r in rows) / sum(r[f"zstd{lvl}"] for r in rows)


def bits_per_value(rows, size):
    values = sum(r["tokens"] * r["channels"] for r in rows)
    return 8 * sum(r[size] for r in rows) / values


def rel_error(rows):
    """Relative L2 error of the dequantized tensor, in %."""
    return 100 * np.sqrt(sum(r["sq_err"] for r in rows) / sum(r["sq_ref"] for r in rows))


def describe_shapes(info):
    parts = []
    for t, heads, tokens, channels in info["shapes"]:
        prefix = f"{t}: " if info["hybrid"] else ""
        parts.append(f"{prefix}{heads} KV heads x {tokens} tokens x {channels} channels")
    return "; ".join(parts)


def single_token(info):
    return all(s[2] < 2 for s in info["shapes"])


def variant_label(quant, layout):
    return f"{QUANT_LABEL[quant]}, {LAYOUT_LABEL[layout]}"


# ---------------------------------------------------------------- per model
def model_summary(info, rows):
    name = info["model"]
    lines = [f"# KV cache quantization + compression: {name}", "",
             f"- Source: `kvc-{name}.pt`, dtype {info['dtype']}",
             f"- Layers: {info['layers']} total, {info['kv_layers']} with KV cache"
             + (f" (skipped: {', '.join(info['skipped'])})" if info["skipped"] else ""),
             f"- Per head: {describe_shapes(info)}",
             "- Quantization: FP8 E4M3 with fp32 scale per token/channel; "
             "Q8_0 with fp16 scale per 32 values",
             "- row = per token (quantize and store token-major), "
             "column = per channel (quantize and store channel-major)",
             "- Ratio = original bytes / stored bytes (higher is better); "
             "error = relative L2 error of the dequantized tensor", "",
             "## Overall", "",
             "| Tensor | Quant | Layout | Quantized ratio | zstd -3 ratio | zstd -19 ratio "
             "| Bits/value (zstd -19) | Rel. error |",
             "|---|---|---|---|---|---|---|---|"]
    for kind in KINDS:
        for quant, layout in VARIANTS:
            s = select(rows, kind=kind, quant=quant, layout=layout)
            lines.append(f"| {kind} | {quant} | {layout} | {ratio(s, 'quantized'):.3f} "
                         f"| {ratio(s, 'zstd3'):.3f} | {ratio(s, 'zstd19'):.3f} "
                         f"| {bits_per_value(s, 'zstd19'):.2f} | {rel_error(s):.3f}% |")

    for kind in KINDS:
        cols = [(q, l) for q, l in VARIANTS]
        lines += ["", f"## Per layer: {kind} (zstd -19 ratio / rel. error)", "",
                  "| Layer | Type | " + " | ".join(f"{q} {l}" for q, l in cols) + " |",
                  "|---" * (len(cols) + 2) + "|"]
        for layer_id in sorted({r["layer"] for r in rows}):
            cells = [str(layer_id), select(rows, layer=layer_id)[0]["layer_type"]]
            for q, l in cols:
                s = select(rows, layer=layer_id, kind=kind, quant=q, layout=l)
                cells.append(f"{ratio(s, 'zstd19'):.3f} / {rel_error(s):.3f}%")
            lines.append("| " + " | ".join(cells) + " |")

    with open(f"{OUT_DIR}/{name}/summary.md", "w") as f:
        f.write("\n".join(lines) + "\n")


def bar_group(ax, x, values_by_variant, width):
    """One bar per variant around each x; color = quantization, hatch = layout."""
    n = len(values_by_variant)
    for i, ((quant, layout), values) in enumerate(values_by_variant.items()):
        offset = (i - (n - 1) / 2) * width
        ax.bar(x + offset, values, width * 0.92, color=QUANT_COLORS[quant],
               hatch=HATCHES[layout], edgecolor="white", linewidth=0,
               label=variant_label(quant, layout))


def model_chart(info, rows):
    name = info["model"]
    kv_layers = sorted({r["layer"] for r in rows})
    full_layers = sorted({r["layer"] for r in select(rows, layer_type="full")})

    fig = plt.figure(figsize=(13, 12))
    grid = fig.add_gridspec(3, 2, height_ratios=[1.1, 1, 1])

    # (top) end-to-end ratio for each tensor / zstd level
    ax = fig.add_subplot(grid[0, :])
    groups = [(kind, lvl) for kind in KINDS for lvl in ZSTD_LEVELS]
    x = np.arange(len(groups))
    values = {v: [ratio(select(rows, kind=k, quant=v[0], layout=v[1]), f"zstd{lvl}") for k, lvl in groups]
              for v in VARIANTS}
    bar_group(ax, x, values, width=0.8 / len(VARIANTS))
    ax.set_xticks(x, [f"{kind} / zstd -{lvl}" for kind, lvl in groups])
    ax.set_ylabel("Compression ratio vs original")
    ax.set_title(f"Quantize + compress, overall ({info['kv_layers']} KV layers, all heads)")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)

    # (middle) per-layer zstd -19 ratio, (bottom) per-layer relative error
    first = {}
    for i, (metric, ylabel) in enumerate([("ratio", "zstd -19 ratio vs original"),
                                          ("error", "Relative error, %")]):
        for j, kind in enumerate(KINDS):
            ax = fig.add_subplot(grid[1 + i, j], sharey=first.get(metric), sharex=first.get("x"))
            first.setdefault(metric, ax)
            first.setdefault("x", ax)
            if info["hybrid"]:
                for l in full_layers:
                    ax.axvspan(l - 0.5, l + 0.5, color=FULL_ATTN_SHADE, zorder=0)
            for quant, layout in VARIANTS:
                y = []
                for l in kv_layers:
                    s = select(rows, layer=l, kind=kind, quant=quant, layout=layout)
                    y.append(ratio(s, "zstd19") if metric == "ratio" else rel_error(s))
                ax.plot(kv_layers, y, LINE_STYLES[layout], color=QUANT_COLORS[quant], linewidth=1.8)
            ax.set_title(f"{kind.capitalize()}: {'zstd -19 ratio' if metric == 'ratio' else 'quantization error'} per layer")
            ax.grid(alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == 1:
                ax.set_xlabel("Layer")

    notes = [f"Ratio = original ({info['dtype']}) bytes / stored bytes, scales included. "
             "Per-layer lines: color = format, solid = per token, dashed = per channel."]
    if info["hybrid"]:
        notes.append("Gray bands = full-attention layers.")
    if single_token(info):
        notes.append("Only 1 token cached: per-channel scales cover a single value.")
    fig.text(0.5, 0.01, " ".join(notes), ha="center", fontsize=9, color=NOTE_COLOR, wrap=True)
    fig.suptitle(f"{name} KV cache: FP8 vs Q8_0, per token vs per channel, then Zstd")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(f"{OUT_DIR}/{name}/chart.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- overall
def col(kind, quant, layout, metric):
    return f"{kind}_{quant}_{layout}_{metric}"


def overall_table(infos, all_rows):
    table = []
    for info in infos:
        rows = select(all_rows, model=info["model"])
        entry = {"model": info["model"], "dtype": info["dtype"], "kv_layers": info["kv_layers"]}
        for kind in KINDS:
            for quant, layout in VARIANTS:
                s = select(rows, kind=kind, quant=quant, layout=layout)
                entry[col(kind, quant, layout, "quant_ratio")] = round(ratio(s, "quantized"), 4)
                for lvl in ZSTD_LEVELS:
                    entry[col(kind, quant, layout, f"zstd{lvl}_ratio")] = round(ratio(s, f"zstd{lvl}"), 4)
                    entry[col(kind, quant, layout, f"zstd{lvl}_gain")] = round(zstd_gain(s, lvl), 4)
                entry[col(kind, quant, layout, "bits_zstd19")] = round(bits_per_value(s, "zstd19"), 3)
                entry[col(kind, quant, layout, "rel_error_pct")] = round(rel_error(s), 4)
        table.append(entry)
    return table


def overall_summary(infos, table):
    lines = ["# KV cache quantization + compression: all models", "",
             "- Quantization: FP8 E4M3 with fp32 scale per token/channel; "
             "Q8_0 (llama.cpp) with fp16 scale per 32 values",
             "- row = per token (quantize and store token-major), "
             "column = per channel (quantize and store channel-major)",
             "- Compression: zstd -3 and zstd -19 on each quantized per-head file",
             "- Ratio = original bytes / stored bytes, scales included (higher is better)",
             "- Zstd gain = quantized bytes / compressed bytes",
             "- Error = relative L2 error of the dequantized tensor (lower is better)",
             "- Per-model details: `<model>/summary.md` and `<model>/chart.png`",
             "- Interpretation: see [findings.md](findings.md)", "",
             "## Models", "",
             "| Model | dtype | KV layers / total | Per head shape |", "|---|---|---|---|"]
    for info in infos:
        lines.append(f"| {info['model']} | {info['dtype']} | {info['kv_layers']} / {info['layers']} "
                     f"| {describe_shapes(info)} |")

    for kind in KINDS:
        lines += ["", f"## {kind.capitalize()}: ratio vs original (quantized / zstd -3 / zstd -19)", "",
                  "| Model | " + " | ".join(f"{q} {l}" for q, l in VARIANTS) + " |",
                  "|---" * (len(VARIANTS) + 1) + "|"]
        for e in table:
            cells = [f"{e[col(kind, q, l, 'quant_ratio')]:.3f} / {e[col(kind, q, l, 'zstd3_ratio')]:.3f} / "
                     f"{e[col(kind, q, l, 'zstd19_ratio')]:.3f}" for q, l in VARIANTS]
            lines.append(f"| {e['model']} | " + " | ".join(cells) + " |")

        lines += ["", f"## {kind.capitalize()}: Zstd gain on quantized data (zstd -3 / zstd -19)", "",
                  "| Model | " + " | ".join(f"{q} {l}" for q, l in VARIANTS) + " |",
                  "|---" * (len(VARIANTS) + 1) + "|"]
        for e in table:
            cells = [f"{e[col(kind, q, l, 'zstd3_gain')]:.3f} / {e[col(kind, q, l, 'zstd19_gain')]:.3f}"
                     for q, l in VARIANTS]
            lines.append(f"| {e['model']} | " + " | ".join(cells) + " |")

        lines += ["", f"## {kind.capitalize()}: bits per value after zstd -19 / relative error", "",
                  "| Model | " + " | ".join(f"{q} {l}" for q, l in VARIANTS) + " |",
                  "|---" * (len(VARIANTS) + 1) + "|"]
        for e in table:
            cells = [f"{e[col(kind, q, l, 'bits_zstd19')]:.2f} / {e[col(kind, q, l, 'rel_error_pct')]:.3f}%"
                     for q, l in VARIANTS]
            lines.append(f"| {e['model']} | " + " | ".join(cells) + " |")

    lines += ["", "![ratios](overall_ratio.png)", "",
              "![ratios with non-quantized](overall_ratio_with_unquantized.png)", "",
              "![error](overall_error.png)", "",
              "![size vs error](overall_tradeoff.png)"]
    with open(f"{OUT_DIR}/overall_summary.md", "w") as f:
        f.write("\n".join(lines) + "\n")


def overall_ratio_chart(table, excluded):
    """2x2 grid (key/value x zstd -3/-19); bars per model and variant."""
    models = [e["model"] for e in table]
    x = np.arange(len(models))
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), sharex=True, sharey=True)
    for i, kind in enumerate(KINDS):
        for j, lvl in enumerate(ZSTD_LEVELS):
            ax = axes[i, j]
            values = {v: [e[col(kind, *v, f"zstd{lvl}_ratio")] for e in table] for v in VARIANTS}
            bar_group(ax, x, values, width=0.84 / len(VARIANTS))
            ax.set_title(f"{kind.capitalize()} / zstd -{lvl}")
            ax.grid(axis="y", alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xticks(x, models, rotation=30, ha="right")
        axes[i, 0].set_ylabel("Compression ratio vs original")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=len(VARIANTS),
               bbox_to_anchor=(0.5, 0.965), fontsize=9)
    fig.suptitle("KV cache quantized (FP8 / Q8_0) then compressed: ratio vs original by model")
    note = ("Ratio = original bytes / compressed bytes, scales included. Original is bf16 except "
            "Llama-2 (fp16) and gpt2 (fp32). Hatched = per channel.")
    if excluded:
        note += f" Not shown: {', '.join(excluded)}."
    fig.text(0.5, 0.01, note, ha="center", fontsize=9, color=NOTE_COLOR)
    fig.tight_layout(rect=(0, 0.03, 1, 0.925))
    fig.savefig(f"{OUT_DIR}/overall_ratio.png", dpi=150)
    plt.close(fig)


def log_percent_axis(ax):
    """Log-scale y axis labelled with plain numbers (0.3, 0.5, 1, 2) instead of 10^x."""
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 3, 5)))
    ax.yaxis.set_major_formatter(PLAIN_NUMBER)
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))


def load_lossless(models):
    """{(model, kind, layout, level): ratio} for the original cache compressed with Zstd, no shuffle."""
    lossless = {}
    for lvl, folder in LOSSLESS_DIRS.items():
        with open(f"{folder}/overall_results.csv") as f:
            for e in csv.DictReader(f):
                if e["model"] not in models:
                    continue
                for kind in KINDS:
                    for layout in LAYOUTS:
                        lossless[e["model"], kind, layout, lvl] = float(e[f"{kind}_zstd_{layout}_plain"])
    return lossless


def overall_ratio_with_unquantized_chart(table, excluded):
    """Like overall_ratio_chart, plus the non-quantized cache compressed with the same Zstd level."""
    models = [e["model"] for e in table]
    lossless = load_lossless(set(models))
    x = np.arange(len(models))
    bars = [("none", layout) for layout in LAYOUTS] + VARIANTS
    width = 0.86 / len(bars)
    fig, axes = plt.subplots(2, 2, figsize=(16, 9.5), sharex=True, sharey=True)
    for i, kind in enumerate(KINDS):
        for j, lvl in enumerate(ZSTD_LEVELS):
            ax = axes[i, j]
            for k, (quant, layout) in enumerate(bars):
                if quant == "none":
                    values = [lossless[m, kind, layout, lvl] for m in models]
                    color, label = UNQUANTIZED_COLOR, f"not quantized, {LAYOUT_LABEL[layout]}"
                else:
                    values = [e[col(kind, quant, layout, f"zstd{lvl}_ratio")] for e in table]
                    color, label = QUANT_COLORS[quant], variant_label(quant, layout)
                ax.bar(x + (k - (len(bars) - 1) / 2) * width, values, width * 0.92, color=color,
                       hatch=HATCHES[layout], edgecolor="white", linewidth=0, label=label)
            ax.set_title(f"{kind.capitalize()} / zstd -{lvl}")
            ax.grid(axis="y", alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xticks(x, models, rotation=30, ha="right")
        axes[i, 0].set_ylabel("Compression ratio vs original")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 0.965), fontsize=9)
    fig.suptitle("KV cache compressed with Zstd: not quantized vs FP8 / Q8_0, ratio vs original by model")
    note = ("Ratio = original bytes / compressed bytes, scales included. Hatched = per channel. "
            "Original is bf16 except Llama-2 (fp16) and gpt2 (fp32).\n"
            "Not quantized = original cache, no shuffle (from results-zstd3-xz6 and results-zstd19-xz9).")
    if excluded:
        note += f" Not shown: {', '.join(excluded)}."
    fig.text(0.5, 0.01, note, ha="center", fontsize=9, color=NOTE_COLOR, linespacing=1.5)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    fig.savefig(f"{OUT_DIR}/overall_ratio_with_unquantized.png", dpi=150)
    plt.close(fig)


def overall_error_chart(table, excluded):
    """Relative error per model and variant (key / value panels)."""
    models = [e["model"] for e in table]
    x = np.arange(len(models))
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
    for ax, kind in zip(axes, KINDS):
        values = {v: [e[col(kind, *v, "rel_error_pct")] for e in table] for v in VARIANTS}
        bar_group(ax, x, values, width=0.84 / len(VARIANTS))
        ax.set_title(f"{kind.capitalize()} cache")
        log_percent_axis(ax)
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks(x, models, rotation=30, ha="right")
    axes[0].set_ylabel("Relative L2 error, % (log scale)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=len(VARIANTS),
               bbox_to_anchor=(0.5, 0.93), fontsize=9)
    fig.suptitle("Quantization error by model (lower is better)")
    note = "Error = ||dequantized - original|| / ||original||, over all layers and heads. Hatched = per channel."
    if excluded:
        note += f" Not shown: {', '.join(excluded)}."
    fig.text(0.5, 0.01, note, ha="center", fontsize=9, color=NOTE_COLOR)
    fig.tight_layout(rect=(0, 0.04, 1, 0.86))
    fig.savefig(f"{OUT_DIR}/overall_error.png", dpi=150)
    plt.close(fig)


def overall_tradeoff_chart(table, excluded):
    """Size (bits/value after zstd -19) vs error, one point per model and variant."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True, sharex=True)
    for ax, kind in zip(axes, KINDS):
        for quant, layout in VARIANTS:
            xs = [e[col(kind, quant, layout, "bits_zstd19")] for e in table]
            ys = [e[col(kind, quant, layout, "rel_error_pct")] for e in table]
            ax.scatter(xs, ys, s=55, color=QUANT_COLORS[quant], marker=MARKERS[layout],
                       edgecolor="white", linewidth=1.2, zorder=3, label=variant_label(quant, layout))
        ax.set_title(f"{kind.capitalize()} cache")
        ax.set_xlabel("Bits per value after zstd -19 (scales included)")
        log_percent_axis(ax)
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Relative L2 error, % (log scale)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=len(VARIANTS),
               bbox_to_anchor=(0.5, 0.93), fontsize=9)
    fig.suptitle("Size vs quantization error: lower-left is better (one point per model)")
    note = "Each point is one model's whole key or value cache."
    if excluded:
        note += f" Not shown: {', '.join(excluded)}."
    fig.text(0.5, 0.01, note, ha="center", fontsize=9, color=NOTE_COLOR)
    fig.tight_layout(rect=(0, 0.04, 1, 0.86))
    fig.savefig(f"{OUT_DIR}/overall_tradeoff.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    paths = [p for p in glob.glob("kvc*.pt") if model_name(p) not in SKIP_MODELS]
    paths.sort(key=lambda p: os.path.getsize(p), reverse=True)
    if ARGS.charts_only:
        results = [load_model(model_name(p)) for p in paths]
    else:
        with Pool(min(len(paths), os.cpu_count())) as pool:
            results = pool.map(process_model, paths)
    results.sort(key=lambda r: r[0]["model"].lower())

    infos = [info for info, _ in results]
    all_rows = [row for _, rows in results for row in rows]
    for info, rows in results:
        model_summary(info, rows)
        model_chart(info, rows)

    table = overall_table(infos, all_rows)
    write_csv(f"{OUT_DIR}/overall_results.csv", table)
    overall_summary(infos, table)

    excluded = [i["model"] for i in infos if single_token(i)]
    charted = [e for e in table if e["model"] not in excluded]
    overall_ratio_chart(charted, excluded)
    overall_ratio_with_unquantized_chart(charted, excluded)
    overall_error_chart(charted, excluded)
    overall_tradeoff_chart(charted, excluded)
    print(open(f"{OUT_DIR}/overall_summary.md").read())


if __name__ == "__main__":
    main()
