# Findings: maximum levels (zstd 19, xz 9), with byte shuffle

Read this alongside [overall_summary.md](overall_summary.md), which the script regenerates. This file is written by hand and the script does not overwrite it. For the default levels, see `../results-zstd3-xz6/findings.md`. For default vs maximum level, see `../results-level-comparison/`.

The variants are a layout (row = per token, column = per channel) combined with a shuffle (plain = none, byte = byte-plane shuffle). K2-Horizon-7B is excluded from the shuffle and layout items; see item 10.

## Byte shuffle

1. **Byte shuffle lets zstd -19 catch up with LZMA.** Unshuffled, LZMA's best variant beats zstd -19's by about 2–9 points. With byte shuffle, Zstd improves by 10–15% on bf16 and GPT-2. Its best variant comes within 1% of LZMA's best for most models, and even edges ahead for gpt-oss (keys +0.3%, values +0.7%), GPT-2 keys (+0.2%) and Llama-3.1 keys (+0.1%). LZMA keeps a clear lead only for fp16 Llama-2 (6.5–7%) and for Gemma-4-12B and Llama-3.1 values (2–3%).
2. **The best overall variant is per channel + byte shuffle for keys in every model**, with LZMA or zstd -19. Apart from fp16 Llama-2, where LZMA leads by 7%, the two compressors are within 1.2% of each other. On bf16 it reaches 1.46–1.48x, against 1.33–1.39x for the best unshuffled variant.
3. **For values, byte shuffle with LZMA is the best choice** in every model except gpt-oss, where zstd -19 with byte shuffle is 0.7% ahead. With LZMA and byte shuffle, per token vs per channel differs by under 2%.
4. **fp16 benefits least from byte shuffle.** For Llama-2, byte shuffle with Zstd gives +0.1% to +2.8%, against +10–15% for the bf16 models. LZMA still gets +4–8% from byte shuffle. The fp16 high byte carries 2 mantissa bits as well as the sign and 5 exponent bits, so it is less repetitive than bf16's sign-and-exponent byte.
5. **LZMA ratios are identical to the default-level run** for every variant (xz -9 vs xz -6), so all LZMA byte-shuffle results there apply here too.

## Layout (per token vs per channel)

6. **Keys compress better per channel, and byte shuffle widens the gap.** With LZMA, per channel helps keys in every model: +1.0% (Llama-2) to +3.1% (GPT-2) unshuffled, +1.2% to +4.5% with byte shuffle. With zstd -19 the gain is +1.8% to +2.5% unshuffled on bf16 (nothing on fp16/fp32), and +1.9% to +5.0% with byte shuffle. This fits the known behaviour of keys: each channel stays in a similar range across tokens, with some channels much larger than the rest.
7. **Values have no consistent winner.** The two layouts are within about ±2.5% for every variant. Unshuffled, per token is slightly better for Llama-2/3.1, gemma-4-12B and gpt-oss; per channel wins for Qwen3.5, GPT-2 and gemma-4-E4B.

## Other observations (unshuffled)

8. **The number format matters more than the model.** Unshuffled fp16/fp32 caches (Llama-2, GPT-2) compress only 1.07–1.13x; bf16 caches (Llama-3.1, Qwen3.5, Gemma-4, gpt-oss) 1.25–1.39x. bf16 spends 8 bits on the exponent and only 7 on the mantissa, so the byte holding the sign and exponent repeats a lot. fp16 packs mantissa bits into both bytes. Byte shuffle helps fp32 GPT-2 about as much as bf16 (+11–13% with zstd -19), but helps fp16 much less (item 4).
9. **Layer 0 values are an outlier in every RoPE model.** Llama, Gemma and gpt-oss compress 1.9–2.6x there with per-token storage, versus 1.4–2.0x per channel. A layer-0 value depends only on the token, so repeated prompt tokens produce byte-identical rows, which per-token storage keeps intact. GPT-2 does not show this, because it adds a position embedding before layer 0. Qwen3.5's first KV layer is layer 3. In hybrid models, gpt-oss's sliding-window layers compress better than its full-attention layers when stored per token (key zstd 1.276 vs 1.233), which shows as a zig-zag in its per-layer chart. In Gemma-4 the two layer types differ little.
10. **K2-Horizon-7B is not comparable.** Its dump holds only 1 cached token, so each file is a single 256-byte vector and the row and column files are identical. Byte shuffle barely helps it: zstd -19 reaches 1.03x, and LZMA stays below 1x (0.81–0.86x), because compressor headers outweigh any saving on such small files. It is left out of the cross-model charts.
