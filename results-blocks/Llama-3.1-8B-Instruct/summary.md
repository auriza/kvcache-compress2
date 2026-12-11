# Block size and dictionary: Llama-3.1-8B-Instruct

- dtype bfloat16, 32 KV layers, per-head file size 32000 bytes
- Dictionary training layers: 1, 5, 9, 13, 17, 21, 25, 29; dictionary size 16384 bytes; all ratios below are on the other layers
- Ratio = raw bytes / compressed bytes (dictionary not counted)

## zstd -3

| Tensor | Variant | Per head | Per head + dict | Per layer | Per layer + dict | Best gain vs per head |
|---|---|---|---|---|---|---|
| key | per token, no shuffle | 1.274 | 1.274 | 1.275 | 1.275 | +0.08% |
| key | per token, byte shuffle | 1.295 | 1.325 | 1.351 | 1.339 | +4.32% |
| key | per channel, no shuffle | 1.268 | 1.269 | 1.272 | 1.270 | +0.33% |
| key | per channel, byte shuffle | 1.363 | 1.381 | 1.402 | 1.391 | +2.88% |
| value | per token, no shuffle | 1.290 | 1.290 | 1.291 | 1.291 | +0.08% |
| value | per token, byte shuffle | 1.311 | 1.335 | 1.368 | 1.352 | +4.34% |
| value | per channel, no shuffle | 1.277 | 1.275 | 1.278 | 1.277 | +0.10% |
| value | per channel, byte shuffle | 1.313 | 1.328 | 1.359 | 1.341 | +3.52% |

## zstd -19

| Tensor | Variant | Per head | Per head + dict | Per layer | Per layer + dict | Best gain vs per head |
|---|---|---|---|---|---|---|
| key | per token, no shuffle | 1.270 | 1.274 | 1.274 | 1.276 | +0.47% |
| key | per token, byte shuffle | 1.406 | 1.407 | 1.415 | 1.416 | +0.74% |
| key | per channel, no shuffle | 1.294 | 1.284 | 1.307 | 1.302 | +1.04% |
| key | per channel, byte shuffle | 1.466 | 1.463 | 1.474 | 1.473 | +0.58% |
| value | per token, no shuffle | 1.287 | 1.290 | 1.291 | 1.292 | +0.38% |
| value | per token, byte shuffle | 1.423 | 1.423 | 1.433 | 1.434 | +0.71% |
| value | per channel, no shuffle | 1.276 | 1.277 | 1.283 | 1.278 | +0.49% |
| value | per channel, byte shuffle | 1.418 | 1.418 | 1.426 | 1.427 | +0.68% |
