# KV cache compression experiments

How well can a transformer's KV cache be compressed? This repository splits saved KV caches from 8 models into one file per layer, head and tensor (key or value), then compares:

1. **Lossless compression** with Zstd and LZMA, stored per token or per channel, with and without byte shuffle.
2. **Compression level**: default (zstd -3, xz -6) vs maximum (zstd -19, xz -9), including speed.
3. **Quantization before compression**: FP8 (E4M3) vs Q8_0 (llama.cpp), per token or per channel, then zstd -3 / -19, including quantization error.
4. **Larger blocks and trained dictionaries**: zstd per layer instead of per head, with and without a trained Zstd dictionary.

## Data

The `kvc-*.pt` files are `transformers` `DynamicCache` objects saved with `torch.save`. They are stored with [Git LFS](https://git-lfs.com/) (about 200 MB in total), so install `git-lfs` and run `git lfs install` before cloning, or run `git lfs pull` afterwards. Each was produced by running `model.generate` on the prompt "What is KV cache?" (120 new tokens); see the "Generate KV cache" cells in `kvc.ipynb`.

| Model | dtype | KV layers used | Per head (tokens x channels) | Notes |
|---|---|---|---|---|
| gemma-4-12B | bf16 | 48 / 48 | 125 x 256 (sliding), 125 x 512 (full) | hybrid sliding-window / full attention |
| gemma-4-E4B | bf16 | 24 / 42 | 125 x 256, 125 x 512 | 18 shared-KV layers have no cache of their own |
| gpt-oss-20b | bf16 | 24 / 24 | 124 x 64 | hybrid sliding-window / full attention |
| gpt2 | fp32 | 12 / 12 | 125 x 64 | |
| K2-Horizon-7B | bf16 | 36 / 36 | 1 x 128 | **only 1 cached token**, so not comparable; excluded from cross-model charts |
| Llama-2-7b-hf | fp16 | 32 / 32 | 126 x 128 | |
| Llama-3.1-8B-Instruct | bf16 | 32 / 32 | 125 x 128 | |
| Qwen3.5-9B | bf16 | 8 / 32 | 124 x 256 | 24 linear-attention layers have no KV cache |

Terms used throughout:

- **Per token (row):** one token's channels are stored together.
- **Per channel (column):** one channel's values across all tokens are stored together.
- **Byte shuffle:** byte 0 of every value, then byte 1, and so on, as in Blosc or HDF5.
- **Ratio:** original bytes ÷ stored bytes, so higher is better. For quantized data, the scales are included in the stored bytes.

## How to run

### Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers numpy matplotlib zstandard jupyter accelerate
```

The results here were produced with Python 3.12, torch 2.15, transformers 5.24, numpy 2.5, matplotlib 3.11 and zstandard 0.26. `transformers` is needed even though no model runs, because the `.pt` files contain pickled `DynamicCache` objects.
`jupyter` is only needed to open `kvc.ipynb`; start it with `jupyter notebook`. `accelerate` is only needed to regenerate the caches in the notebook (`device_map="auto"`).

### Run the experiments

Run from the repository folder. Each script picks up every `kvc*.pt` file in that folder.

```bash
# 1. Lossless, default levels (zstd -3, xz -6) -> results-zstd3-xz6/   (a couple of minutes)
python kvc_compress_all.py

# 2. Lossless, maximum levels (zstd -19, xz -9) -> results-zstd19-xz9/ (about 5 minutes)
python kvc_compress_all.py --zstd-level 19 --lzma-preset 9

# 3. Default vs maximum level + speed test -> results-level-comparison/ (about 3 minutes; needs 1 and 2)
python compare_levels.py

# 4. Quantize (FP8 / Q8_0), then zstd -3 / -19 -> results-quant/       (under a minute)
#    The "with non-quantized" chart reads the results of 1 and 2.
python kvc_quantize.py

# 5. Per layer + trained dictionaries, zstd -3 / -19 -> results-blocks/ (about 2 minutes; needs 1)
python kvc_blocks.py
```

`kvc_compress_all.py`, `kvc_quantize.py` and `kvc_blocks.py` accept `--charts-only`, which redraws the summaries and charts from existing results without compressing anything again.

Disk use is about 1.7 GB for each lossless results folder 1 GB for `results-quant/` and 2.5 GB for `results-blocks/`. They hold every per-head file: raw, shuffled or quantized, and compressed.

### Output

Each results folder contains:

- **`overall_summary.md`:** tables for all models.
- **`overall_results.csv`:** the numbers behind those tables.
- **`findings.md`:** a written interpretation.
- **`overall_*.png`:** cross-model charts.
- **`<model>/`:** `summary.md`, `chart.png` (with per-layer detail), `results.csv` (one row per file), and the per-head files themselves.

## Results

Ranges are for the bf16 models (Gemma-4, gpt-oss, Llama-3.1, Qwen3.5). Details and the other formats are in each folder's `findings.md`.

| Method | Lossy | Ratio vs bf16 original | Compression speed (1 thread) | Error |
|---|---|---|---|---|
| zstd -3 | no | 1.25–1.30x | about 850 MB/s | 0 |
| zstd -3 + byte shuffle, per channel | no | 1.31–1.39x | about 850 MB/s | 0 |
| zstd -19 + byte shuffle, per channel | no | 1.42–1.48x | 12–22 MB/s | 0 |
| xz -6 + byte shuffle (best lossless) | no | 1.42–1.49x | 4–5.5 MB/s | 0 |
| zstd -3 + byte shuffle, per channel, **per layer** | no | 1.36–1.40x | not measured | 0 |
| zstd -19 + byte shuffle, per channel, **per layer + dictionary** | no | 1.43–1.48x | not measured | 0 |
| Q8_0 per channel + zstd -3 | yes | 1.88–1.95x | about 850 MB/s (Zstd only) | 0.33–0.54% |
| FP8 per channel + zstd -3 | yes | 2.31–2.41x | about 850 MB/s (Zstd only) | about 2.6% |

Speeds are for compression only: neither the byte shuffle nor quantization was timed. The per-layer rows are measured on the test layers only (three quarters of each model's layers; see below). Error is the relative L2 error of the dequantized cache. It measures distortion of the tensor, not its effect on model output.

### Lossless

- **The number format matters most.** bf16 compresses about 1.25–1.39x even without help, because its sign-and-exponent byte repeats a lot. fp16 (Llama-2) and fp32 (GPT-2) reach only 1.07–1.13x.
- **Byte shuffle is the biggest single gain:** +4–14% with LZMA, and +10–15% with zstd -19. With zstd -3 the gain is small (+2–4%) unless the data is stored per channel (+7–10% for keys).
- **Keys compress better per channel,** especially after byte shuffle: +1–7% over per token. For values, the direction makes little difference.
- **xz -9 gives exactly the same ratios as xz -6,** because every per-head file (at most 128 KB) is far smaller than the 8 MB window xz -6 already uses. zstd -19 only pays off together with byte shuffle.
- **Layer 0 values compress 1.9–2.6x** in RoPE models (stored per token, unshuffled), because repeated prompt tokens produce identical rows.

![Lossless ratio, default levels](results-zstd3-xz6/overall_ratio.png)

![Lossless ratio, maximum levels](results-zstd19-xz9/overall_ratio.png)

![Compression speed](results-level-comparison/speed.png)

### Quantize, then compress

- **FP8 + Zstd is the smallest option,** at about 2.3–2.4x. Zstd removes a further 13–23% after quantization, because FP8's exponent bits repeat a lot.
- **Q8_0 + Zstd reaches about 1.9–2.0x.** Q8_0's int8 values look nearly random, so Zstd saves only 0–8%.
- **Q8_0 is much more accurate:** its best variant has 4.6–7.5x lower error than FP8's.
- **For Q8_0 keys, per channel is 1.2–3.2x more accurate than per token,** because a few outlier channels otherwise inflate each block's scale. The 3D plots in [`plot/README.md`](plot/README.md) show these channels.
- **zstd -19 adds at most about 1.5% over zstd -3** on quantized data, apart from GPT-2 FP8 values (4%).

![Ratio including the non-quantized cache](results-quant/overall_ratio_with_unquantized.png)

![Size vs quantization error](results-quant/overall_tradeoff.png)

### Larger blocks and trained dictionaries

Each per-layer file joins that layer's per-head files, so every method compresses the same bytes. Dictionaries (16 KB) are trained on a quarter of each model's layers, and all ratios are measured on the other layers. The dictionary is not counted in the stored size, because it would be stored once per model.

- **Per layer helps zstd -3 with byte shuffle by +0.5–5.5%,** closing about a third of the gap to zstd -19 per head. Unshuffled data changes by ±0.3% at most.
- **With zstd -19, per layer gains at most about 1%,** and fp16 Llama-2 values get slightly worse.
- **Trained dictionaries add little at these sizes (16–128 KB per head),** and sometimes lower the ratio by up to 1.8%. On top of per-layer blocks they change ratios by −2.2% to +1.4%.
- **Tiny blocks are the exception.** K2-Horizon's 256-byte heads barely compress per head (0.99–1.03x). A dictionary adds +12–17%, and per layer + dictionary +22–25% (up to 1.29x).
- **zstd -19 per layer + dictionary now matches xz -6 per head** on most bf16 models. It is ahead for gpt-oss, Llama-3.1 keys and GPT-2 keys, within 1% for the rest, and still 6–8% behind on fp16 Llama-2.

![Per head vs per layer, with and without a dictionary](results-blocks/overall_ratio.png)

## Recommendations

| Goal | Use | Expected (bf16) |
|---|---|---|
| Lossless, fast | byte shuffle + zstd -3, keys stored per channel, a whole layer per block | about 1.36–1.40x; about 850 MB/s per head (per layer not timed) |
| Lossless, best ratio | byte shuffle + zstd -19 per channel, a whole layer per block | about 1.45x, matching xz -6 on most bf16 models; zstd -19 is about 3–4x faster than xz -6 |
| Lossy, accurate | Q8_0 (keys per channel, values per token) + zstd -3 | about 1.9–2.0x; keys 0.33–0.45% error, values 0.53–0.89% |
| Lossy, smallest | FP8 E4M3 per channel + zstd -3 | about 2.4x, about 2.6% error |

General points:

- **Use byte shuffle whenever data is lossless** 16-bit or 32-bit floats. It costs one transpose and never hurt Zstd by more than 0.3%.
- **Compress at least 100 KB at a time.** Use a trained Zstd dictionary only when blocks must stay small (a few KB or less); for larger blocks it adds almost nothing.
- **There is no reason to use xz -9:** it gives the same ratios as xz -6 and runs slower. Pick zstd -19 over xz when speed matters.
- **Quantize keys per channel and values per token.** Keys need per-channel scales for accuracy. Values gain less from per-channel scales (Q8_0 error 0.43–0.53% vs 0.53–0.89% per token), and per token suits a cache that grows one token at a time. Per-channel storage of a growing cache needs a buffer of recent tokens held in full precision until a block fills, as in KIVI.

## Caveats

- **One short prompt per model** (about 125 tokens). Longer contexts may compress differently. In particular, the layer-0 effect depends on how often tokens repeat.
- **Small files.** In experiments 1–3, each file is one head (at most 128 KB), so compressor headers and the lack of shared context limit the ratios. Experiment 4 measures how much larger blocks recover.
- **Error is measured on the tensor, not on model output.** Perplexity and downstream accuracy were not measured.
- **Speeds are single-threaded** in Python bindings and vary between runs. The xz -9 speed varied between 1.1 and 3.6 MB/s across runs.

## Suggested better methods

These follow from the results above. Apart from the larger blocks and dictionaries in item 2, none of them were tested here.

1. **Split bf16 by field, then entropy-code the exponent.** Byte shuffle already gets most of its gain from separating the sign-and-exponent byte, but it splits along byte boundaries: in bf16 the lowest exponent bit sits in the mantissa byte, and in fp16 the "exponent" byte also carries 2 mantissa bits. Splitting each value into an exponent stream and a sign-plus-mantissa stream, then coding the exponent with Huffman or ANS, separates the predictable part from the near-random part more cleanly. ZipNN and DFloat11 do this for bf16 model weights. In one sampled head (Llama-3.1, layer 10), the sign-and-exponent byte carried only about 2.8 bits of information per value (order-0 entropy).
2. **Match the block size to the cache layout.** Tested in `results-blocks/`: whole layers gain up to 5.5% with zstd -3, and dictionaries matter only for tiny blocks. Untested: page-sized blocks, such as vLLM's 16-token pages (about 4 KB per head in bf16). These are what a paged cache would compress, and the size where a trained dictionary should help most.
3. **Reduce outliers before quantizing.** The per-channel advantage for keys comes from outlier channels. A Hadamard rotation (QuaRot), or quantizing keys before RoPE (KVQuant), spreads or removes outliers. That should make per-token formats, and lower-bit ones such as 4-bit, considerably more accurate.
4. **Use lower-bit, asymmetric KV quantization:** keys per channel and values per token at 2–4 bits, with a small full-precision window for recent tokens, as in KIVI. Entropy-code the result, because low-bit codes are often far from uniform.
5. **Store less in the first place.** Evicting tokens (H2O, SnapKV), compressing to low rank (Palu, or architectures such as MLA), and sharing KV across layers (as gemma-4-E4B already does) can reduce the cache by more than any compressor. Each can be combined with the methods above.
6. **Measure quality, not just tensor error.** Before choosing a lossy method, check perplexity and task accuracy with the compressed cache plugged back into generation. Tensor error does not reliably predict either.

## Files

| File | Purpose |
|---|---|
| `kvc_compress_all.py` | Lossless experiment: split per head, per token / per channel, optional byte shuffle, Zstd + LZMA |
| `compare_levels.py` | Default vs maximum level, plus a compression speed test |
| `kvc_quantize.py` | FP8 / Q8_0 quantization, then zstd -3 / -19, with error measurement |
| `kvc_blocks.py` | Per head vs per layer, with and without trained Zstd dictionaries, zstd -3 / -19 |
| `kvc.ipynb` | Notebook that generates the `kvc-*.pt` caches and visualizes them (per-layer heatmaps, L2 norms, value histograms, KIVI-style 3D surfaces) |
| `kvc-llama2.ipynb` | Earlier notebook: loads the Llama-2 cache and compares visualizations written by different coding agents (Qwen3.8 with Hax, Claude Opus 5.5 with Claude Code) |
| `install_pytorch.sh` | Notes for setting up PyTorch, `transformers` and Jupyter on CPU or a CUDA 12.8 GPU cluster |
| `plot/` | Notebook output: `seq-<model>.pt` (generated token IDs), `<model>/kvc_l*.png` and `kvc_h*.png` (per-layer and per-head plots), `out-<model>.png` (3D \|K\| / \|V\| surfaces). Only `seq-<model>.pt` and `out-<model>.png` are committed; the per-layer and per-head plots are generated locally by `kvc.ipynb`. See [`plot/README.md`](plot/README.md) for an explanation of the `out-<model>.png` plots |
| `results-*/` | Results; see each folder's `overall_summary.md` and `findings.md` |
