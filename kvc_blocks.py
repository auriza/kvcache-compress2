"""Compress the KV cache in larger blocks (per layer instead of per head) and
with trained Zstd dictionaries, and compare with per-head compression.

Storage variants are the lossless ones from kvc_compress_all.py:
  layout  row = per token, column = per channel
  shuffle plain = none, byte = byte-plane shuffle (applied per head)

Compression methods, each with zstd -3 and zstd -19:
  head         one file per layer/head/key-or-value (as in kvc_compress_all.py)
  head+dict    same, with a trained Zstd dictionary
  layer        one file per layer/key-or-value: that layer's head files concatenated
  layer+dict   same, with a trained Zstd dictionary

A per-layer file is exactly the concatenation of its per-head files, so the
methods compress identical bytes and differ only in block boundaries.

Dictionaries are trained per model, tensor (key/value), variant and Zstd level,
on 4 KB chunks of the per-head files of a quarter of the layers (every 4th layer
of each layer type, starting from the second). All ratios are measured on the
remaining layers only, so no dictionary is tested on data it was trained on.
The dictionary is not counted in the compressed size: it is trained once per
model and reused for every cache.

Usage: python kvc_blocks.py [--charts-only]

Output (results-blocks/):
  <model>/kv_layer/        raw per-layer files  L<layer>_<kind>_<layout>_<shuffle>.bin
  <model>/kv_compressed/   per-layer .zst3, .zst19, .dict.zst3, .dict.zst19
  <model>/dicts/           trained dictionaries  <kind>_<layout>_<shuffle>.zst<level>.dict
  <model>/results.csv      one row per layer/kind/variant, sizes for every method
  <model>/summary.md       per-model summary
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
import numpy as np
import torch
import zstandard

parser = argparse.ArgumentParser(description="Per-layer and dictionary Zstd compression of KV caches.")
parser.add_argument("--charts-only", action="store_true")
ARGS = parser.parse_args()

OUT_DIR = "results-blocks"
PREVIOUS_DIR = "results-zstd3-xz6"   # per-head results with LZMA (xz -6) for reference
SKIP_MODELS = {"llama2"}
ZSTD_LEVELS = [3, 19]
DICT_SIZE = 16 * 1024
CHUNK = 4096                          # training sample size

KINDS = ["key", "value"]
LAYOUTS = ["row", "column"]
SHUFFLES = ["plain", "byte"]
VARIANTS = [(layout, s) for layout in LAYOUTS for s in SHUFFLES]
METHODS = ["head", "head_dict", "layer", "layer_dict"]
METHOD_LABEL = {"head": "per head", "head_dict": "per head + dictionary",
                "layer": "per layer", "layer_dict": "per layer + dictionary"}
METHOD_COLORS = {"head": "#9c9c9c", "head_dict": "#257de0",
                 "layer": "#f47230", "layer_dict": "#00b894"}
VARIANT_LABEL = {("row", "plain"): "per token, no shuffle", ("row", "byte"): "per token, byte shuffle",
                 ("column", "plain"): "per channel, no shuffle", ("column", "byte"): "per channel, byte shuffle"}
CHART_VARIANT = ("column", "byte")     # best lossless variant, used in the ratio chart
MARKERS = {("row", "plain"): "o", ("column", "byte"): "s"}
NOTE_COLOR = "#666666"

INT_VIEW = {2: torch.int16, 4: torch.int32}


def model_name(path):
    return os.path.basename(path).removeprefix("kvc-").removesuffix(".pt")


def layer_type(layer):
    return "sliding" if "SlidingWindow" in type(layer).__name__ else "full"


def has_kv(layer):
    return isinstance(getattr(layer, "keys", None), torch.Tensor)


def to_bytes(t):
    t = t.contiguous()
    return t.view(INT_VIEW[t.element_size()]).numpy().tobytes()


def byte_shuffle(raw, itemsize):
    return np.frombuffer(raw, np.uint8).reshape(-1, itemsize).T.tobytes()


def head_bytes(data, layout, shuffle):
    """Bytes of one head [tokens, channels], as stored by kvc_compress_all.py."""
    raw = to_bytes(data if layout == "row" else data.T)
    return byte_shuffle(raw, data.element_size()) if shuffle == "byte" else raw


def split_layers(kv_layers):
    """Training layers: every 4th layer of each layer type, starting from the second."""
    train = set()
    for t in sorted({t for _, t in kv_layers}):
        of_type = [l for l, lt in kv_layers if lt == t]
        train.update(of_type[1::4] or of_type[:1])
    return train


# ---------------------------------------------------------------- compress
def process_model(path):
    name = model_name(path)
    for sub in ["kv_layer", "kv_compressed", "dicts"]:
        os.makedirs(f"{OUT_DIR}/{name}/{sub}", exist_ok=True)

    cache = torch.load(path, map_location="cpu", weights_only=False)
    kv_layers = [(i, layer_type(l)) for i, l in enumerate(cache.layers) if has_kv(l)]
    train = split_layers(kv_layers)

    # per-head bytes: heads[kind, layout, shuffle][layer] = [bytes per head]
    heads = {}
    for layer_id, _ in kv_layers:
        layer = cache.layers[layer_id]
        for kind, tensor in [("key", layer.keys), ("value", layer.values)]:
            for layout, shuffle in VARIANTS:
                heads.setdefault((kind, layout, shuffle), {})[layer_id] = [
                    head_bytes(tensor[0, h], layout, shuffle) for h in range(tensor.shape[1])]

    rows = []
    dict_sizes = set()
    for (kind, layout, shuffle), by_layer in heads.items():
        variant = f"{kind}_{layout}_{shuffle}"
        samples = [h[i:i + CHUNK] for l in train for h in by_layer[l] for i in range(0, len(h), CHUNK)]
        dict_size = min(DICT_SIZE, sum(map(len, samples)) // 4)
        dict_sizes.add(dict_size)

        compressors = {}
        for lvl in ZSTD_LEVELS:
            d = zstandard.train_dictionary(dict_size, samples, level=lvl)
            with open(f"{OUT_DIR}/{name}/dicts/{variant}.zst{lvl}.dict", "wb") as f:
                f.write(d.as_bytes())
            compressors[lvl] = (zstandard.ZstdCompressor(level=lvl),
                                zstandard.ZstdCompressor(level=lvl, dict_data=d))

        for layer_id, lt in kv_layers:
            head_list = by_layer[layer_id]
            layer_raw = b"".join(head_list)
            file = f"L{layer_id:02d}_{variant}"
            with open(f"{OUT_DIR}/{name}/kv_layer/{file}.bin", "wb") as f:
                f.write(layer_raw)
            row = {"model": name, "layer": layer_id, "layer_type": lt,
                   "split": "train" if layer_id in train else "test",
                   "kind": kind, "layout": layout, "shuffle": shuffle,
                   "heads": len(head_list), "raw": len(layer_raw), "dict_size": dict_size}
            for lvl, (plain, with_dict) in compressors.items():
                layer_z = plain.compress(layer_raw)
                layer_zd = with_dict.compress(layer_raw)
                for ext, content in [(f"zst{lvl}", layer_z), (f"dict.zst{lvl}", layer_zd)]:
                    with open(f"{OUT_DIR}/{name}/kv_compressed/{file}.bin.{ext}", "wb") as f:
                        f.write(content)
                row[f"head_z{lvl}"] = sum(len(plain.compress(h)) for h in head_list)
                row[f"head_dict_z{lvl}"] = sum(len(with_dict.compress(h)) for h in head_list)
                row[f"layer_z{lvl}"] = len(layer_z)
                row[f"layer_dict_z{lvl}"] = len(layer_zd)
            rows.append(row)

    info = {"model": name, "dtype": str(cache.layers[kv_layers[0][0]].keys.dtype).removeprefix("torch."),
            "kv_layers": len(kv_layers), "train_layers": sorted(train),
            "single_token": all(cache.layers[l].keys.shape[2] < 2 for l, _ in kv_layers),
            "head_bytes": sorted({len(hs[0]) for hs in heads[("key", "row", "plain")].values()}),
            "dict_sizes": sorted(dict_sizes)}
    write_csv(f"{OUT_DIR}/{name}/results.csv", rows)
    with open(f"{OUT_DIR}/{name}/info.json", "w") as f:
        json.dump(info, f, indent=1)
    print(f"done {name}: {len(rows)} layer files, train layers {sorted(train)}")
    return info, rows


def load_model(name):
    with open(f"{OUT_DIR}/{name}/info.json") as f:
        info = json.load(f)
    with open(f"{OUT_DIR}/{name}/results.csv") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in r:
            if k == "layer" or k == "heads" or k == "raw" or k == "dict_size" or "_z" in k:
                r[k] = int(r[k])
    return info, rows


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------- metrics
def select(rows, **filters):
    return [r for r in rows if all(r[k] == v for k, v in filters.items())]


def ratio(rows, method, lvl):
    return sum(r["raw"] for r in rows) / sum(r[f"{method}_z{lvl}"] for r in rows)


def previous_lzma(name, kind, layout, shuffle, layers):
    """Per-head xz -6 ratio from the earlier experiment, on the same layers."""
    path = f"{PREVIOUS_DIR}/{name}/results.csv"
    if not os.path.exists(path):
        return None
    raw = comp = 0
    with open(path) as f:
        for r in csv.DictReader(f):
            if (r["kind"], r["layout"], r["shuffle"]) == (kind, layout, shuffle) and int(r["layer"]) in layers:
                raw += int(r["raw"])
                comp += int(r["lzma"])
    return raw / comp if comp else None


def check_against_previous(table_rows):
    """Per-head, no-dictionary ratios over all layers must match the earlier experiment."""
    worst = 0.0
    for lvl, folder in [(3, "results-zstd3-xz6"), (19, "results-zstd19-xz9")]:
        path = f"{folder}/overall_results.csv"
        if not os.path.exists(path):
            continue
        with open(path) as f:
            previous = {e["model"]: e for e in csv.DictReader(f)}
        for model in {r["model"] for r in table_rows}:
            for kind in KINDS:
                for layout, shuffle in VARIANTS:
                    s = select(table_rows, model=model, kind=kind, layout=layout, shuffle=shuffle)
                    old = float(previous[model][f"{kind}_zstd_{layout}_{shuffle}"])
                    worst = max(worst, abs(ratio(s, "head", lvl) - old))
    return worst


# ---------------------------------------------------------------- summaries
def model_summary(info, rows):
    name = info["model"]
    test = select(rows, split="test")
    lines = [f"# Block size and dictionary: {name}", "",
             f"- dtype {info['dtype']}, {info['kv_layers']} KV layers, per-head file size "
             f"{', '.join(str(b) for b in info['head_bytes'])} bytes",
             f"- Dictionary training layers: {', '.join(map(str, info['train_layers']))}; "
             f"dictionary size {rows[0]['dict_size']} bytes; all ratios below are on the other layers",
             "- Ratio = raw bytes / compressed bytes (dictionary not counted)", ""]
    for lvl in ZSTD_LEVELS:
        lines += [f"## zstd -{lvl}", "",
                  "| Tensor | Variant | Per head | Per head + dict | Per layer | Per layer + dict | Best gain vs per head |",
                  "|---|---|---|---|---|---|---|"]
        for kind in KINDS:
            for layout, shuffle in VARIANTS:
                s = select(test, kind=kind, layout=layout, shuffle=shuffle)
                r = {m: ratio(s, m, lvl) for m in METHODS}
                best = max(r[m] for m in METHODS[1:])
                lines.append(f"| {kind} | {VARIANT_LABEL[layout, shuffle]} | "
                             + " | ".join(f"{r[m]:.3f}" for m in METHODS)
                             + f" | {(best / r['head'] - 1) * 100:+.2f}% |")
        lines.append("")
    with open(f"{OUT_DIR}/{name}/summary.md", "w") as f:
        f.write("\n".join(lines))


def overall_table(infos, all_rows):
    table = []
    for info in infos:
        test = select(all_rows, model=info["model"], split="test")
        test_layers = {r["layer"] for r in test}
        for kind in KINDS:
            for layout, shuffle in VARIANTS:
                s = select(test, kind=kind, layout=layout, shuffle=shuffle)
                e = {"model": info["model"], "kind": kind, "layout": layout, "shuffle": shuffle,
                     "raw_test_bytes": sum(r["raw"] for r in s)}
                for lvl in ZSTD_LEVELS:
                    for m in METHODS:
                        e[f"{m}_z{lvl}"] = round(ratio(s, m, lvl), 4)
                prev = previous_lzma(info["model"], kind, layout, shuffle, test_layers)
                e["head_xz6"] = round(prev, 4) if prev else ""
                table.append(e)
    return table


def overall_summary(infos, table, check):
    lines = ["# Block size and trained dictionaries: all models", "",
             "- Methods: per head (as before), per head + trained dictionary, per layer "
             "(all heads of a layer's key or value in one file), per layer + trained dictionary",
             f"- Dictionaries: {DICT_SIZE // 1024} KB (smaller for tiny models), trained per model, tensor, "
             "variant and level on 4 KB chunks of a quarter of the layers. "
             "All ratios are on the remaining (test) layers; the dictionary is not counted",
             "- Ratio = raw bytes / compressed bytes (higher is better)",
             "- Previous best = per-head xz -6 from `results-zstd3-xz6/`, on the same test layers",
             f"- Check: per-head ratios over all layers match the earlier experiments "
             f"(largest difference {check:.4f})",
             "- Interpretation: see [findings.md](findings.md)", "",
             "## Models", "", "| Model | dtype | Per-head file size (bytes) | Test layers | Dictionary size |",
             "|---|---|---|---|---|"]
    for info in infos:
        lines.append(f"| {info['model']} | {info['dtype']} | {', '.join(map(str, info['head_bytes']))} "
                     f"| {info['kv_layers'] - len(info['train_layers'])} of {info['kv_layers']} "
                     f"| {', '.join(str(d) for d in info['dict_sizes'])} bytes |")

    for lvl in ZSTD_LEVELS:
        for kind in KINDS:
            lines += ["", f"## {kind.capitalize()}, zstd -{lvl}: per head / head + dict / layer / layer + dict", "",
                      "| Model | " + " | ".join(VARIANT_LABEL[v] for v in VARIANTS) + " |",
                      "|---" * (len(VARIANTS) + 1) + "|"]
            for info in infos:
                cells = []
                for layout, shuffle in VARIANTS:
                    e = next(e for e in table if (e["model"], e["kind"], e["layout"], e["shuffle"])
                             == (info["model"], kind, layout, shuffle))
                    cells.append(" / ".join(f"{e[f'{m}_z{lvl}']:.3f}" for m in METHODS))
                lines.append(f"| {info['model']} | " + " | ".join(cells) + " |")

    lines += ["", "## Best result vs previous best (byte shuffle, per channel)", "",
              "| Model | Tensor | Per head zstd -19 | Per layer + dict zstd -19 | Previous best: per head xz -6 |",
              "|---|---|---|---|---|"]
    for info in infos:
        for kind in KINDS:
            e = next(e for e in table if (e["model"], e["kind"], e["layout"], e["shuffle"])
                     == (info["model"], kind, *CHART_VARIANT))
            lines.append(f"| {info['model']} | {kind} | {e['head_z19']:.3f} | {e['layer_dict_z19']:.3f} "
                         f"| {e['head_xz6'] if e['head_xz6'] == '' else format(e['head_xz6'], '.3f')} |")

    lines += ["", "![ratios](overall_ratio.png)", "", "![gain](overall_gain.png)"]
    with open(f"{OUT_DIR}/overall_summary.md", "w") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------- charts
def entry(table, model, kind, variant):
    return next(e for e in table if (e["model"], e["kind"], e["layout"], e["shuffle"]) == (model, kind, *variant))


def overall_ratio_chart(table, models):
    """2x2 (key/value x zstd level): bars per model for the 4 methods, best lossless variant."""
    x = np.arange(len(models))
    width = 0.84 / len(METHODS)
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), sharex=True, sharey=True)
    for i, kind in enumerate(KINDS):
        for j, lvl in enumerate(ZSTD_LEVELS):
            ax = axes[i, j]
            for k, m in enumerate(METHODS):
                values = [entry(table, model, kind, CHART_VARIANT)[f"{m}_z{lvl}"] for model in models]
                ax.bar(x + (k - (len(METHODS) - 1) / 2) * width, values, width * 0.92,
                       color=METHOD_COLORS[m], label=METHOD_LABEL[m])
            prev = [entry(table, model, kind, CHART_VARIANT)["head_xz6"] for model in models]
            ax.scatter(x, [p if p != "" else np.nan for p in prev], marker="_", s=900, color="#191919",
                       linewidth=2, zorder=4, label="previous best: per head, xz -6")
            ax.set_title(f"{kind.capitalize()} / zstd -{lvl}")
            ax.set_ylim(0.9, None)
            ax.grid(axis="y", alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xticks(x, models, rotation=30, ha="right")
        axes[i, 0].set_ylabel("Compression ratio")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=5,
               bbox_to_anchor=(0.5, 0.965), fontsize=9)
    fig.suptitle("Block size and trained dictionary: byte shuffle, per channel (best lossless variant)")
    fig.text(0.5, 0.01, "Ratio = raw / compressed, on test layers only (dictionary not counted). "
             "K2-Horizon-7B has 1 cached token, so its per-head files are only 256 bytes.",
             ha="center", fontsize=9, color=NOTE_COLOR)
    fig.tight_layout(rect=(0, 0.03, 1, 0.925))
    fig.savefig(f"{OUT_DIR}/overall_ratio.png", dpi=150)
    plt.close(fig)


def overall_gain_chart(table, models, excluded):
    """Dot plot: % gain over per head, for the 3 other methods and 2 variants."""
    y = np.arange(len(models))
    points = [(m, v) for m in METHODS[1:] for v in MARKERS]
    offsets = np.linspace(-0.3, 0.3, len(points))
    fig, axes = plt.subplots(2, 2, figsize=(13, 0.9 * len(models) + 3), sharey=True, sharex=True)
    for i, kind in enumerate(KINDS):
        for j, lvl in enumerate(ZSTD_LEVELS):
            ax = axes[i, j]
            ax.axvline(0, color=NOTE_COLOR, linewidth=1)
            for (m, v), off in zip(points, offsets):
                gains = [(entry(table, model, kind, v)[f"{m}_z{lvl}"] /
                          entry(table, model, kind, v)[f"head_z{lvl}"] - 1) * 100 for model in models]
                ax.scatter(gains, y + off, s=50, color=METHOD_COLORS[m], marker=MARKERS[v],
                           edgecolor="white", linewidth=1.2, zorder=3,
                           label=f"{METHOD_LABEL[m]}, {VARIANT_LABEL[v]}")
            ax.set_title(f"{kind.capitalize()} / zstd -{lvl}")
            ax.grid(axis="x", alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
            if i == 1:
                ax.set_xlabel("Ratio change vs per head, %")
        axes[i, 0].set_yticks(y, models)
    axes[0, 0].invert_yaxis()
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 0.955), fontsize=9)
    fig.suptitle("Gain over per-head compression: right of 0 = better")
    note = "Test layers only. Circles = per token, no shuffle; squares = per channel, byte shuffle."
    for model in excluded:
        gains = [(entry(table, model, k, v)[f"{m}_z{lvl}"] / entry(table, model, k, v)[f"head_z{lvl}"] - 1) * 100
                 for k in KINDS for lvl in ZSTD_LEVELS for m in METHODS[1:] for v in MARKERS]
        note += f" Not shown: {model} (1 cached token, 256-byte heads): {min(gains):+.0f}% to {max(gains):+.0f}%."
    fig.text(0.5, 0.01, note, ha="center", fontsize=9, color=NOTE_COLOR)
    fig.tight_layout(rect=(0, 0.03, 1, 0.9))
    fig.savefig(f"{OUT_DIR}/overall_gain.png", dpi=150)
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
    check = check_against_previous(all_rows)
    print(f"largest difference vs earlier per-head ratios: {check:.5f}")

    table = overall_table(infos, all_rows)
    write_csv(f"{OUT_DIR}/overall_results.csv", table)
    overall_summary(infos, table, check)
    models = [i["model"] for i in infos]
    overall_ratio_chart(table, models)
    excluded = [i["model"] for i in infos if i["single_token"]]
    overall_gain_chart(table, [m for m in models if m not in excluded], excluded)
    print(open(f"{OUT_DIR}/overall_summary.md").read())


if __name__ == "__main__":
    main()
