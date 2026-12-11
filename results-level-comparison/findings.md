# Findings: default vs maximum compression level

See [summary.md](summary.md) for the numbers. "Change" is the level-3 ratio relative to level 19, so a negative change means level 19 compresses better. K2-Horizon-7B (1 cached token) is excluded below.

1. **xz -6 and xz -9 produce identical ratios** for every file, layout and shuffle. Presets 6–9 only enlarge the dictionary, and each per-head file (at most 128 KB) already fits in the 8 MiB preset-6 dictionary. xz -9 is still 1.5–5x slower (1.1–3.6 vs about 4–5.5 MB/s; this figure varied between runs), probably because it sets up a 64 MiB match finder for every small file.
2. **Unshuffled, zstd -19 hardly pays off.** It improves per-channel bf16 storage by about 2% (keys) and up to 1.3% (values in gemma-4-E4B and Qwen3.5). Per token, level 19 is about 0.1–0.35% *worse* than level 3. For fp16 and fp32 it changes nothing meaningful.
3. **With byte shuffle, zstd -19 pays off clearly:** level 3 is 6–8.5% worse than level 19 on bf16 and GPT-2. That is the difference between zstd -3 gaining about 2% from byte shuffle and zstd -19 gaining 10–15%. The exception is fp16 Llama-2, at 0–2.5%.
4. **Speed** (single thread, unshuffled data; varies a few percent between runs): zstd -3 runs at about 800–900 MB/s, zstd -19 at 12–22 MB/s (40–70x slower), xz -6 at about 4–5.5 MB/s, and xz -9 at 1.1–3.6 MB/s. The byte shuffle itself is not timed; it is a simple transpose, and optimized libraries such as Blosc run it far faster than these compressors.
5. **Practical takeaways for bf16 caches:**
   - **Fastest:** zstd -3 with byte shuffle, stored per channel, reaches about 1.35–1.38x for keys and 1.31–1.39x for values at about 850 MB/s. That is close to unshuffled LZMA (1.29–1.39x) at roughly 150x the speed.
   - **Best ratio for the time:** zstd -19 with byte shuffle, stored per channel, reaches 1.46–1.47x for keys and 1.42–1.48x for values. That is within 1.2% of the best LZMA result for keys and within 3% for values, and zstd -19 runs 2.5–4x faster than xz -6.
   - **Best ratio overall:** LZMA with byte shuffle (xz -6 is enough; -9 adds nothing), at about 5 MB/s.
