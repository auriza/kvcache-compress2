# Findings: quantize (FP8 / Q8_0), then compress (zstd -3 / -19)

Read this alongside [overall_summary.md](overall_summary.md), which the script regenerates. This file is written by hand and the script does not overwrite it. K2-Horizon-7B (1 cached token) is excluded except in item 8.

Setup: FP8 = E4M3 with one fp32 scale per token or per channel (amax / 448). Q8_0 = llama.cpp format, one fp16 scale per 32 values (amax / 127), in llama.cpp's interleaved block layout. Quantization and storage share the same direction: per token (row) or per channel (column). Ratios are against the original cache size, scales included.

## Size

1. **FP8 + Zstd gives the smallest files: 2.2–2.4x** smaller than the original 16-bit cache (bf16 models and fp16 Llama-2). Q8_0 + Zstd gives 1.9–2.0x, and 2.26x for gpt-oss keys stored per token. For fp32 GPT-2 the ratios double: FP8 4.4–5.1x, Q8_0 3.8–4.1x. For comparison, the best lossless result on bf16 was 1.42–1.49x (byte shuffle + LZMA; `../results-zstd3-xz6/`).
2. **Zstd compresses FP8 much better than Q8_0.** Before Zstd, both are about 8.1–8.5 bits per value, scales included. Zstd then shrinks FP8 by a further 13–23%, because its 4 exponent bits are highly repetitive, as with bf16. Q8_0's int8 values are close to random, so Zstd shrinks them by only 0–8%. The exception is gpt-oss keys stored per token (17%), where outlier channels force a large block scale and most other values round to small integers. After zstd -19, FP8 uses 6.3–7.3 bits per value and Q8_0 uses 7.1–8.5.
3. **zstd -3 is enough.** zstd -19 improves on zstd -3 by at most about 1.5%, apart from GPT-2 FP8 values (4%). Unlike the lossless byte-shuffled data, the quantized bytes give zstd -19 little extra to find.

## Accuracy

4. **Q8_0 is much more accurate than FP8:** each model's best Q8_0 variant has 4.6–7.5x lower error than its best FP8 variant. Comparing only per-token storage, the gap can shrink to 1.7x (gpt-oss keys). FP8 E4M3 has only 3 mantissa bits, so its relative error is 1.7–2.6% whichever direction the scale is computed in: as a floating-point format, its precision is relative to each value. Q8_0 spreads 8 bits evenly across each block of 32 values: 0.32–0.53% per channel and 0.53–1.04% per token.
5. **So the two formats trade size for accuracy:** Q8_0 costs about 1–1.7 more bits per value after compression, and its best error is 4.6–7.5x lower. In the trade-off chart the two formats form separate clusters: FP8 is never more accurate than Q8_0, and for every model the smallest FP8 variant is smaller than the smallest Q8_0 variant. The one exception to the size order is gpt-oss keys stored per token, where Q8_0 (7.1 bits) is smaller than FP8 per token (7.3 bits), though still larger than FP8 per channel (6.7 bits).

## Per token vs per channel

6. **Keys: per channel is more accurate with Q8_0, and FP8 compresses better per channel.**
   - Q8_0 per channel reduces key error by about 1.2–3.2x (gpt-oss: 0.33% vs 1.04%). A few key channels carry much larger values than the rest, so per-token blocks get a large scale that crushes the small channels. This matches the KIVI observation that keys should be quantized per channel.
   - The cost is size: Q8_0 per channel compresses 2–19% worse, because Zstd finds less to remove than in per-token blocks.
   - For FP8, per channel compresses keys 3–14% better, with slightly higher error (about 2.6% vs 1.7–2.5%).
7. **Values: the direction matters little.** For FP8, size is within about ±1.3% (GPT-2: +7% per channel) and error within about 0.5 points. Q8_0 per channel is slightly more accurate (for example gemma-4-12B: 0.46% vs 0.89%) and 2–5% larger.

## Other observations

8. **K2-Horizon-7B is not comparable.** With 1 cached token, each per-channel scale covers a single value, so per-channel files *grow* to 0.40–0.75x of the original size. Per token, it behaves like the other models before compression (1.9x), but Zstd makes its 132-byte files slightly larger.
9. **gpt-oss shows a zig-zag between sliding-window and full-attention layers** for keys stored per token, in both compression ratio and error (see `gpt-oss-20b/chart.png`). Layer-0 values remain the most compressible layer in RoPE models.
