# Block size and dictionary: gemma-4-12B

- dtype bfloat16, 48 KV layers, per-head file size 64000, 128000 bytes
- Dictionary training layers: 1, 6, 10, 11, 15, 20, 25, 30, 34, 35, 39, 44; dictionary size 16384 bytes; all ratios below are on the other layers
- Ratio = raw bytes / compressed bytes (dictionary not counted)

## zstd -3

| Tensor | Variant | Per head | Per head + dict | Per layer | Per layer + dict | Best gain vs per head |
|---|---|---|---|---|---|---|
| key | per token, no shuffle | 1.268 | 1.269 | 1.269 | 1.269 | +0.07% |
| key | per token, byte shuffle | 1.294 | 1.328 | 1.347 | 1.353 | +4.52% |
| key | per channel, no shuffle | 1.268 | 1.269 | 1.269 | 1.269 | +0.09% |
| key | per channel, byte shuffle | 1.352 | 1.370 | 1.391 | 1.390 | +2.83% |
| value | per token, no shuffle | 1.294 | 1.294 | 1.294 | 1.293 | -0.00% |
| value | per token, byte shuffle | 1.319 | 1.350 | 1.370 | 1.373 | +4.04% |
| value | per channel, no shuffle | 1.279 | 1.279 | 1.279 | 1.279 | -0.00% |
| value | per channel, byte shuffle | 1.329 | 1.346 | 1.370 | 1.368 | +3.05% |

## zstd -19

| Tensor | Variant | Per head | Per head + dict | Per layer | Per layer + dict | Best gain vs per head |
|---|---|---|---|---|---|---|
| key | per token, no shuffle | 1.266 | 1.269 | 1.268 | 1.270 | +0.32% |
| key | per token, byte shuffle | 1.408 | 1.412 | 1.414 | 1.414 | +0.49% |
| key | per channel, no shuffle | 1.293 | 1.280 | 1.300 | 1.299 | +0.54% |
| key | per channel, byte shuffle | 1.455 | 1.458 | 1.461 | 1.460 | +0.39% |
| value | per token, no shuffle | 1.291 | 1.293 | 1.293 | 1.294 | +0.23% |
| value | per token, byte shuffle | 1.432 | 1.436 | 1.439 | 1.439 | +0.50% |
| value | per channel, no shuffle | 1.281 | 1.281 | 1.286 | 1.281 | +0.35% |
| value | per channel, byte shuffle | 1.431 | 1.435 | 1.437 | 1.436 | +0.46% |
