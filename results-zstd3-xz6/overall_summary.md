# KV cache compression: all models

- Zstd level 3, LZMA (xz) preset 6; ratio = raw / compressed (higher is better)
- Layout: row = per token (token-major), column = per channel (channel-major)
- Shuffle: plain, byte (plain = no shuffle)
- Per-model details: `<model>/summary.md` and `<model>/chart.png`
- Interpretation: see [findings.md](findings.md)

## Models

| Model | dtype | KV layers / total | Per head shape | Skipped layers |
|---|---|---|---|---|
| gemma-4-12B | bfloat16 | 48 / 48 | full: 1 KV heads x 125 tokens x 512 channels; sliding: 8 KV heads x 125 tokens x 256 channels | - |
| gemma-4-E4B | bfloat16 | 24 / 42 | full: 2 KV heads x 125 tokens x 512 channels; sliding: 2 KV heads x 125 tokens x 256 channels | DummyLayer |
| gpt-oss-20b | bfloat16 | 24 / 24 | full: 8 KV heads x 124 tokens x 64 channels; sliding: 8 KV heads x 124 tokens x 64 channels | - |
| gpt2 | float32 | 12 / 12 | 12 KV heads x 125 tokens x 64 channels | - |
| K2-Horizon-7B | bfloat16 | 36 / 36 | 8 KV heads x 1 tokens x 128 channels | - |
| Llama-2-7b-hf | float16 | 32 / 32 | 32 KV heads x 126 tokens x 128 channels | - |
| Llama-3.1-8B-Instruct | bfloat16 | 32 / 32 | 8 KV heads x 125 tokens x 128 channels | - |
| Qwen3.5-9B | bfloat16 | 8 / 32 | 4 KV heads x 124 tokens x 256 channels | LinearAttentionLayer |

## Key / zstd compression ratio

| Model | row / plain | row / byte | column / plain | column / byte | Best |
|---|---|---|---|---|---|
| gemma-4-12B | 1.268 | 1.296 | 1.268 | 1.354 | column / byte |
| gemma-4-E4B | 1.273 | 1.305 | 1.273 | 1.363 | column / byte |
| gpt-oss-20b | 1.258 | 1.307 | 1.253 | 1.376 | column / byte |
| gpt2 | 1.077 | 1.104 | 1.077 | 1.167 | column / byte |
| K2-Horizon-7B | 0.986 | 1.004 | 0.986 | 1.004 | row / byte |
| Llama-2-7b-hf | 1.074 | 1.075 | 1.074 | 1.076 | column / byte |
| Llama-3.1-8B-Instruct | 1.272 | 1.295 | 1.268 | 1.365 | column / byte |
| Qwen3.5-9B | 1.269 | 1.294 | 1.269 | 1.379 | column / byte |

## Key / lzma compression ratio

| Model | row / plain | row / byte | column / plain | column / byte | Best |
|---|---|---|---|---|---|
| gemma-4-12B | 1.357 | 1.455 | 1.382 | 1.474 | column / byte |
| gemma-4-E4B | 1.368 | 1.451 | 1.387 | 1.478 | column / byte |
| gpt-oss-20b | 1.291 | 1.411 | 1.329 | 1.460 | column / byte |
| gpt2 | 1.072 | 1.202 | 1.105 | 1.216 | column / byte |
| K2-Horizon-7B | 0.810 | 0.854 | 0.810 | 0.854 | row / byte |
| Llama-2-7b-hf | 1.093 | 1.144 | 1.104 | 1.188 | column / byte |
| Llama-3.1-8B-Instruct | 1.321 | 1.416 | 1.351 | 1.467 | column / byte |
| Qwen3.5-9B | 1.325 | 1.414 | 1.356 | 1.477 | column / byte |

## Value / zstd compression ratio

| Model | row / plain | row / byte | column / plain | column / byte | Best |
|---|---|---|---|---|---|
| gemma-4-12B | 1.289 | 1.315 | 1.278 | 1.329 | column / byte |
| gemma-4-E4B | 1.301 | 1.339 | 1.287 | 1.385 | column / byte |
| gpt-oss-20b | 1.300 | 1.345 | 1.290 | 1.346 | column / byte |
| gpt2 | 1.078 | 1.100 | 1.078 | 1.128 | column / byte |
| K2-Horizon-7B | 0.990 | 1.006 | 0.990 | 1.006 | row / byte |
| Llama-2-7b-hf | 1.100 | 1.100 | 1.090 | 1.087 | row / plain |
| Llama-3.1-8B-Instruct | 1.286 | 1.307 | 1.276 | 1.313 | column / byte |
| Qwen3.5-9B | 1.266 | 1.292 | 1.266 | 1.345 | column / byte |

## Value / lzma compression ratio

| Model | row / plain | row / byte | column / plain | column / byte | Best |
|---|---|---|---|---|---|
| gemma-4-12B | 1.371 | 1.462 | 1.369 | 1.441 | row / byte |
| gemma-4-E4B | 1.378 | 1.459 | 1.387 | 1.487 | column / byte |
| gpt-oss-20b | 1.325 | 1.420 | 1.321 | 1.421 | column / byte |
| gpt2 | 1.075 | 1.210 | 1.093 | 1.210 | row / byte |
| K2-Horizon-7B | 0.810 | 0.857 | 0.810 | 0.857 | row / byte |
| Llama-2-7b-hf | 1.130 | 1.176 | 1.124 | 1.175 | row / byte |
| Llama-3.1-8B-Instruct | 1.369 | 1.459 | 1.362 | 1.435 | row / byte |
| Qwen3.5-9B | 1.335 | 1.424 | 1.357 | 1.443 | column / byte |

## Best variant per model

| Model | Tensor | Best overall | Ratio | vs plain row, same compressor |
|---|---|---|---|---|
| gemma-4-12B | key | lzma column byte | 1.474 | +8.62% |
| gemma-4-12B | value | lzma row byte | 1.462 | +6.68% |
| gemma-4-E4B | key | lzma column byte | 1.478 | +8.08% |
| gemma-4-E4B | value | lzma column byte | 1.487 | +7.94% |
| gpt-oss-20b | key | lzma column byte | 1.460 | +13.07% |
| gpt-oss-20b | value | lzma column byte | 1.421 | +7.22% |
| gpt2 | key | lzma column byte | 1.216 | +13.52% |
| gpt2 | value | lzma row byte | 1.210 | +12.58% |
| K2-Horizon-7B | key | zstd row byte | 1.004 | +1.81% |
| K2-Horizon-7B | value | zstd row byte | 1.006 | +1.64% |
| Llama-2-7b-hf | key | lzma column byte | 1.188 | +8.67% |
| Llama-2-7b-hf | value | lzma row byte | 1.176 | +4.05% |
| Llama-3.1-8B-Instruct | key | lzma column byte | 1.467 | +11.02% |
| Llama-3.1-8B-Instruct | value | lzma row byte | 1.459 | +6.57% |
| Qwen3.5-9B | key | lzma column byte | 1.477 | +11.49% |
| Qwen3.5-9B | value | lzma column byte | 1.443 | +8.03% |

![ratios](overall_ratio.png)

![shuffle gain](overall_shuffle_gain.png)

![layout gain](overall_layout_gain.png)
