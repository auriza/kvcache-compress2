# KV cache compression: all models

- Zstd level 19, LZMA (xz) preset 9; ratio = raw / compressed (higher is better)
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
| gemma-4-12B | 1.266 | 1.408 | 1.294 | 1.456 | column / byte |
| gemma-4-E4B | 1.272 | 1.415 | 1.304 | 1.465 | column / byte |
| gpt-oss-20b | 1.254 | 1.395 | 1.277 | 1.465 | column / byte |
| gpt2 | 1.075 | 1.197 | 1.075 | 1.220 | column / byte |
| K2-Horizon-7B | 1.012 | 1.028 | 1.012 | 1.028 | row / byte |
| Llama-2-7b-hf | 1.073 | 1.078 | 1.073 | 1.103 | column / byte |
| Llama-3.1-8B-Instruct | 1.268 | 1.405 | 1.295 | 1.468 | column / byte |
| Qwen3.5-9B | 1.266 | 1.405 | 1.295 | 1.472 | column / byte |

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
| gemma-4-12B | 1.286 | 1.427 | 1.279 | 1.430 | column / byte |
| gemma-4-E4B | 1.298 | 1.447 | 1.304 | 1.478 | column / byte |
| gpt-oss-20b | 1.296 | 1.430 | 1.289 | 1.431 | column / byte |
| gpt2 | 1.077 | 1.203 | 1.077 | 1.207 | column / byte |
| K2-Horizon-7B | 1.013 | 1.030 | 1.013 | 1.030 | row / byte |
| Llama-2-7b-hf | 1.098 | 1.100 | 1.091 | 1.093 | row / byte |
| Llama-3.1-8B-Instruct | 1.282 | 1.419 | 1.275 | 1.418 | row / byte |
| Qwen3.5-9B | 1.263 | 1.401 | 1.278 | 1.438 | column / byte |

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
| gpt-oss-20b | key | zstd column byte | 1.465 | +16.81% |
| gpt-oss-20b | value | zstd column byte | 1.431 | +10.37% |
| gpt2 | key | zstd column byte | 1.220 | +13.41% |
| gpt2 | value | lzma row byte | 1.210 | +12.58% |
| K2-Horizon-7B | key | zstd row byte | 1.028 | +1.62% |
| K2-Horizon-7B | value | zstd row byte | 1.030 | +1.69% |
| Llama-2-7b-hf | key | lzma column byte | 1.188 | +8.67% |
| Llama-2-7b-hf | value | lzma row byte | 1.176 | +4.05% |
| Llama-3.1-8B-Instruct | key | zstd column byte | 1.468 | +15.74% |
| Llama-3.1-8B-Instruct | value | lzma row byte | 1.459 | +6.57% |
| Qwen3.5-9B | key | lzma column byte | 1.477 | +11.49% |
| Qwen3.5-9B | value | lzma column byte | 1.443 | +8.03% |

![ratios](overall_ratio.png)

![shuffle gain](overall_shuffle_gain.png)

![layout gain](overall_layout_gain.png)
