# Block size and dictionary: gemma-4-E4B

- dtype bfloat16, 24 KV layers, per-head file size 64000, 128000 bytes
- Dictionary training layers: 1, 6, 10, 11, 15, 20; dictionary size 16384 bytes; all ratios below are on the other layers
- Ratio = raw bytes / compressed bytes (dictionary not counted)

## zstd -3

| Tensor | Variant | Per head | Per head + dict | Per layer | Per layer + dict | Best gain vs per head |
|---|---|---|---|---|---|---|
| key | per token, no shuffle | 1.273 | 1.273 | 1.273 | 1.273 | +0.03% |
| key | per token, byte shuffle | 1.305 | 1.338 | 1.324 | 1.342 | +2.84% |
| key | per channel, no shuffle | 1.273 | 1.273 | 1.273 | 1.273 | +0.03% |
| key | per channel, byte shuffle | 1.361 | 1.381 | 1.376 | 1.385 | +1.78% |
| value | per token, no shuffle | 1.306 | 1.306 | 1.307 | 1.307 | +0.05% |
| value | per token, byte shuffle | 1.341 | 1.374 | 1.362 | 1.376 | +2.61% |
| value | per channel, no shuffle | 1.287 | 1.286 | 1.287 | 1.287 | +0.03% |
| value | per channel, byte shuffle | 1.383 | 1.391 | 1.392 | 1.388 | +0.69% |

## zstd -19

| Tensor | Variant | Per head | Per head + dict | Per layer | Per layer + dict | Best gain vs per head |
|---|---|---|---|---|---|---|
| key | per token, no shuffle | 1.272 | 1.273 | 1.276 | 1.274 | +0.35% |
| key | per token, byte shuffle | 1.414 | 1.418 | 1.417 | 1.420 | +0.42% |
| key | per channel, no shuffle | 1.303 | 1.280 | 1.308 | 1.285 | +0.38% |
| key | per channel, byte shuffle | 1.464 | 1.465 | 1.467 | 1.467 | +0.21% |
| value | per token, no shuffle | 1.303 | 1.306 | 1.306 | 1.307 | +0.25% |
| value | per token, byte shuffle | 1.451 | 1.456 | 1.455 | 1.456 | +0.34% |
| value | per channel, no shuffle | 1.302 | 1.291 | 1.307 | 1.291 | +0.38% |
| value | per channel, byte shuffle | 1.474 | 1.477 | 1.477 | 1.477 | +0.21% |
