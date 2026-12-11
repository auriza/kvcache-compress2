# Block size and dictionary: Qwen3.5-9B

- dtype bfloat16, 8 KV layers, per-head file size 63488 bytes
- Dictionary training layers: 7, 23; dictionary size 16384 bytes; all ratios below are on the other layers
- Ratio = raw bytes / compressed bytes (dictionary not counted)

## zstd -3

| Tensor | Variant | Per head | Per head + dict | Per layer | Per layer + dict | Best gain vs per head |
|---|---|---|---|---|---|---|
| key | per token, no shuffle | 1.270 | 1.270 | 1.270 | 1.271 | +0.05% |
| key | per token, byte shuffle | 1.295 | 1.326 | 1.347 | 1.333 | +4.03% |
| key | per channel, no shuffle | 1.270 | 1.270 | 1.270 | 1.271 | +0.05% |
| key | per channel, byte shuffle | 1.379 | 1.388 | 1.403 | 1.390 | +1.72% |
| value | per token, no shuffle | 1.265 | 1.265 | 1.265 | 1.265 | +0.01% |
| value | per token, byte shuffle | 1.290 | 1.319 | 1.343 | 1.329 | +4.11% |
| value | per channel, no shuffle | 1.265 | 1.265 | 1.268 | 1.265 | +0.20% |
| value | per channel, byte shuffle | 1.347 | 1.357 | 1.376 | 1.363 | +2.17% |

## zstd -19

| Tensor | Variant | Per head | Per head + dict | Per layer | Per layer + dict | Best gain vs per head |
|---|---|---|---|---|---|---|
| key | per token, no shuffle | 1.266 | 1.270 | 1.269 | 1.270 | +0.31% |
| key | per token, byte shuffle | 1.405 | 1.412 | 1.411 | 1.412 | +0.50% |
| key | per channel, no shuffle | 1.296 | 1.279 | 1.303 | 1.293 | +0.55% |
| key | per channel, byte shuffle | 1.472 | 1.475 | 1.477 | 1.475 | +0.31% |
| value | per token, no shuffle | 1.262 | 1.265 | 1.267 | 1.266 | +0.39% |
| value | per token, byte shuffle | 1.401 | 1.406 | 1.405 | 1.407 | +0.45% |
| value | per channel, no shuffle | 1.280 | 1.273 | 1.284 | 1.276 | +0.31% |
| value | per channel, byte shuffle | 1.441 | 1.444 | 1.445 | 1.444 | +0.31% |
