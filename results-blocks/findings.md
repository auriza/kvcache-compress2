# Findings: larger blocks (per layer) and trained Zstd dictionaries

Read this alongside [overall_summary.md](overall_summary.md), which the script regenerates. This file is written by hand and the script does not overwrite it.

## Setup

- **Methods:**
  - per head (as in the earlier experiments);
  - per head + a trained dictionary;
  - per layer (all heads of one layer's keys or values in one file);
  - per layer + dictionary.

  Each runs at zstd -3 and zstd -19, on the 4 lossless variants: per token or per channel, with or without byte shuffle.
- **Same bytes, different block boundaries.** A per-layer file is that layer's per-head files concatenated, so the methods compress identical bytes.
- **Train/test split.** Dictionaries (16 KB, or 4.6 KB for K2-Horizon) are trained per model, tensor, variant and level. Training uses a quarter of the layers, covering both sliding-window and full-attention layers. All ratios are measured on the other layers, and the dictionary is not counted in the compressed size: it is trained once per model and reused.
- **Consistency check.** Per-head ratios over all layers match the earlier experiments to within 0.0001.

Per-head files are 16–128 KB for every model except K2-Horizon-7B, whose 1-token cache gives 256-byte files. That size difference drives most of the results.

## Normal-sized heads (16–128 KB)

1. **Per-layer compression helps only byte-shuffled data with zstd -3,** by +0.5–5.5% for both layouts and both tensors. For example, gemma-4-12B keys per channel improve from 1.353 to 1.391, and GPT-2 values per token from 1.102 to 1.163. Unshuffled data changes by no more than ±0.3%.
2. **With zstd -19, larger blocks add at most about 1%.** The best is gpt-oss at +1.1% (keys) and +1.0% (values) with byte shuffle per channel. Level 19 already models a single head well. Fp16 Llama-2 byte-shuffled values even get *worse* per layer: per token, 1.107 becomes 1.088 per layer and 1.064 per layer + dictionary. The likely cause is that zstd picks different internal settings for larger inputs; this wasn't investigated.
3. **A trained dictionary helps little, and sometimes hurts:**
   - Per head with zstd -3 and byte shuffle, it adds up to +4.8% (nothing for Llama-2, slightly negative for gpt-oss), which is less than simply compressing per layer in most cases.
   - Otherwise it mostly changes ratios by about ±0.4%.
   - It hurts unshuffled per-channel data at zstd -19 by 0.4–1.8% (gemma-4-E4B keys: 1.303 becomes 1.280), and gpt-oss byte-shuffled per-channel data at zstd -3 by 0.6–1.2%.
4. **Adding a dictionary on top of per-layer blocks does not help:** results range from -2.2% (Llama-2 values, zstd -19) to +1.4% (gemma-4-E4B keys, zstd -3) compared with per layer alone, and are mostly within ±0.5%. Per-layer blocks (over 100 KB here) already contain enough context, so a 16 KB dictionary has little to add.

## Tiny heads (K2-Horizon-7B, 256 bytes)

5. **Here both methods make a large difference.** Per head, Zstd barely compresses these files (0.99–1.03x), because frame headers and entropy tables outweigh the data.
   - A dictionary per head gives +12–17%.
   - Per-layer blocks (2 KB) give +19–24%.
   - Both together give +22–25%, reaching 1.24x at zstd -3 and 1.29x at zstd -19.

   Per head, LZMA *expanded* these files (0.85x).

## Compared with the previous best

6. **zstd -19 per layer + dictionary, byte shuffle per channel, now matches LZMA** (xz -6 per head, same variant, same test layers) on most bf16 models:
   - **Ahead** for gpt-oss (keys +1.4%, values +1.8%), Llama-3.1 keys (+0.6%) and GPT-2 keys (+0.3%).
   - **Within 1%** for Gemma-4, Qwen3.5, Llama-3.1 values and GPT-2 values.
   - **Behind** only for fp16 Llama-2, by 6–8%.

   zstd -19 is also about 3–4x faster than xz -6 (`../results-level-comparison/`).
7. **The fast path improves too, but stays behind.** zstd -3 with byte shuffle per layer reaches 1.36–1.40x on bf16. That closes about a third of the gap between zstd -3 per head (1.31–1.38x) and zstd -19 per head (1.42–1.47x), at zstd -3 speed.

## Recommendations

- **Compress at least a whole layer (100 KB or more) at a time** when using zstd -3 with byte shuffle: it adds up to 5.5% (speed per layer was not measured).
- **Skip trained dictionaries for blocks of 16 KB or more:** they add almost nothing and can hurt.
- **Use a dictionary when blocks must stay small,** for example a single token, or a paged KV cache (vLLM-style pages of 16 tokens are only a few KB per head). There it recovers most of what small blocks lose: +12–17% on 256-byte blocks here.

## Suggested follow-up

A direct test of page-sized blocks (for example 16 tokens per head per layer, about 4 KB in bf16) would show how much of the dictionary's benefit carries over to real paged caches. This data set covers only very small (256 B) and fairly large (16 KB and up) blocks.
