# Findings: default levels (zstd 3, xz 6), with byte shuffle

Read this alongside [overall_summary.md](overall_summary.md), which the script regenerates. This file is written by hand and the script does not overwrite it. For the maximum levels, see `../results-zstd19-xz9/findings.md`. For default vs maximum level, see `../results-level-comparison/`.

The variants are a layout (row = per token, column = per channel) combined with a shuffle (plain = none, byte = byte-plane shuffle). K2-Horizon-7B is excluded below; see item 8.

## Byte shuffle

1. **Byte shuffle + LZMA is the best combination for every model**, for both keys and values. It reaches 1.42–1.49x on bf16 (Gemma-4, gpt-oss, Llama-3.1, Qwen3.5) and 1.18–1.22x on fp16/fp32 (Llama-2, GPT-2). That is +4% to +14% over the unshuffled per-token baseline with the same compressor.
2. **Zstd -3 gains much less from byte shuffle, unless the data is stored per channel.** On bf16 and GPT-2, per-token storage gains only +2–4% (keys) and +1.6–3.5% (values). Per-channel storage gains +7–10% for keys and +3–8% for values. For fp16 Llama-2, byte shuffle changes almost nothing (-0.3% to +0.2%). It never hurts Zstd by more than 0.3%.
3. **Zstd -3 with byte shuffle, stored per channel, roughly matches unshuffled LZMA.** On bf16 it reaches 1.35–1.38x for keys and 1.31–1.39x for values. Unshuffled LZMA reaches 1.29–1.39x and is about 150x slower (see `../results-level-comparison/`).

## Layout (per token vs per channel)

4. **Byte shuffle makes the per-channel advantage for keys larger.** Unshuffled, per channel helps keys by 0–3% with LZMA and not at all with zstd -3. With byte shuffle it helps by +1.2% to +4.5% with LZMA, and by +4–7% with zstd -3 on bf16 models. One channel's exponent byte barely changes from token to token, and byte shuffle lines those bytes up.
5. **Values have no consistent winner:** the two layouts are within about ±2.5% for most variants. Per channel wins by 3–4% only for gemma-4-E4B and Qwen3.5 with zstd -3 and byte shuffle.

## Unchanged from the unshuffled results

6. Format matters most: bf16 compresses better than fp16/fp32 with or without shuffling. fp16 gains least from byte shuffle, because its high byte carries 2 mantissa bits as well as the sign and exponent.
7. Layer 0 values are still the outlier in RoPE models, and zstd -3 without shuffling shows no per-channel advantage for keys.
8. **K2-Horizon-7B (1 cached token) is still not comparable.** Its row and column files are identical. Byte shuffle barely helps it: zstd -3 reaches about 1.00x, and LZMA stays below 1x (0.85–0.86x), because compressor headers outweigh any saving on such small files.
