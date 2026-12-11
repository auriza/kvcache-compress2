# Block size and dictionary: gpt-oss-20b

- dtype bfloat16, 24 KV layers, per-head file size 15872 bytes
- Dictionary training layers: 2, 3, 10, 11, 18, 19; dictionary size 16384 bytes; all ratios below are on the other layers
- Ratio = raw bytes / compressed bytes (dictionary not counted)

## zstd -3

| Tensor | Variant | Per head | Per head + dict | Per layer | Per layer + dict | Best gain vs per head |
|---|---|---|---|---|---|---|
| key | per token, no shuffle | 1.261 | 1.260 | 1.263 | 1.263 | +0.10% |
| key | per token, byte shuffle | 1.310 | 1.305 | 1.320 | 1.327 | +1.34% |
| key | per channel, no shuffle | 1.255 | 1.253 | 1.255 | 1.254 | +0.01% |
| key | per channel, byte shuffle | 1.378 | 1.370 | 1.385 | 1.394 | +1.21% |
| value | per token, no shuffle | 1.309 | 1.309 | 1.312 | 1.312 | +0.23% |
| value | per token, byte shuffle | 1.353 | 1.352 | 1.364 | 1.375 | +1.64% |
| value | per channel, no shuffle | 1.294 | 1.290 | 1.296 | 1.296 | +0.14% |
| value | per channel, byte shuffle | 1.350 | 1.334 | 1.357 | 1.364 | +1.03% |

## zstd -19

| Tensor | Variant | Per head | Per head + dict | Per layer | Per layer + dict | Best gain vs per head |
|---|---|---|---|---|---|---|
| key | per token, no shuffle | 1.257 | 1.261 | 1.265 | 1.262 | +0.61% |
| key | per token, byte shuffle | 1.398 | 1.400 | 1.414 | 1.414 | +1.14% |
| key | per channel, no shuffle | 1.279 | 1.274 | 1.299 | 1.290 | +1.55% |
| key | per channel, byte shuffle | 1.466 | 1.467 | 1.482 | 1.482 | +1.09% |
| value | per token, no shuffle | 1.305 | 1.309 | 1.313 | 1.313 | +0.61% |
| value | per token, byte shuffle | 1.439 | 1.445 | 1.455 | 1.457 | +1.23% |
| value | per channel, no shuffle | 1.294 | 1.294 | 1.307 | 1.297 | +0.96% |
| value | per channel, byte shuffle | 1.435 | 1.436 | 1.449 | 1.450 | +1.09% |
