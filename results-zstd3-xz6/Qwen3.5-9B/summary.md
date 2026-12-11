# KV cache compression summary: Qwen3.5-9B

- Source: `kvc-Qwen3.5-9B.pt`, dtype bfloat16
- Layers: 32 total, 8 with KV cache (skipped: LinearAttentionLayer)
- Per head: 4 KV heads x 124 tokens x 256 channels
- Zstd level 3, LZMA (xz) preset 6
- Layout: row = per token (token-major), column = per channel (channel-major)
- Shuffle: plain, byte (plain = no shuffle)
- Ratio = raw bytes / compressed bytes (higher is better)

## Overall

| Tensor | Layout | Shuffle | Zstd ratio | LZMA ratio |
|---|---|---|---|---|
| key | row | plain | 1.269 | 1.325 |
| key | row | byte | 1.294 | 1.414 |
| key | column | plain | 1.269 | 1.356 |
| key | column | byte | 1.379 | 1.477 |
| value | row | plain | 1.266 | 1.336 |
| value | row | byte | 1.291 | 1.424 |
| value | column | plain | 1.266 | 1.357 |
| value | column | byte | 1.345 | 1.443 |

## Per layer: key

| Layer | Type | zstd row plain | zstd row byte | zstd column plain | zstd column byte | lzma row plain | lzma row byte | lzma column plain | lzma column byte |
|---|---|---|---|---|---|---|---|---|---|
| 3 | full | 1.273 | 1.302 | 1.273 | 1.371 | 1.331 | 1.416 | 1.364 | 1.471 |
| 7 | full | 1.272 | 1.304 | 1.272 | 1.373 | 1.327 | 1.414 | 1.350 | 1.467 |
| 11 | full | 1.270 | 1.300 | 1.270 | 1.374 | 1.326 | 1.412 | 1.350 | 1.466 |
| 15 | full | 1.267 | 1.290 | 1.267 | 1.381 | 1.319 | 1.411 | 1.357 | 1.483 |
| 19 | full | 1.269 | 1.282 | 1.269 | 1.394 | 1.326 | 1.416 | 1.361 | 1.491 |
| 23 | full | 1.264 | 1.285 | 1.264 | 1.379 | 1.319 | 1.411 | 1.353 | 1.483 |
| 27 | full | 1.267 | 1.287 | 1.267 | 1.367 | 1.323 | 1.413 | 1.350 | 1.472 |
| 31 | full | 1.273 | 1.306 | 1.273 | 1.389 | 1.330 | 1.420 | 1.361 | 1.488 |

## Per layer: value

| Layer | Type | zstd row plain | zstd row byte | zstd column plain | zstd column byte | lzma row plain | lzma row byte | lzma column plain | lzma column byte |
|---|---|---|---|---|---|---|---|---|---|
| 3 | full | 1.276 | 1.315 | 1.276 | 1.347 | 1.368 | 1.453 | 1.377 | 1.444 |
| 7 | full | 1.271 | 1.301 | 1.271 | 1.356 | 1.355 | 1.442 | 1.367 | 1.449 |
| 11 | full | 1.271 | 1.298 | 1.271 | 1.344 | 1.355 | 1.440 | 1.367 | 1.449 |
| 15 | full | 1.270 | 1.277 | 1.270 | 1.337 | 1.348 | 1.427 | 1.358 | 1.438 |
| 19 | full | 1.271 | 1.290 | 1.271 | 1.336 | 1.335 | 1.417 | 1.344 | 1.433 |
| 23 | full | 1.266 | 1.291 | 1.266 | 1.328 | 1.322 | 1.404 | 1.334 | 1.417 |
| 27 | full | 1.262 | 1.276 | 1.262 | 1.319 | 1.307 | 1.396 | 1.324 | 1.413 |
| 31 | full | 1.242 | 1.285 | 1.242 | 1.399 | 1.297 | 1.413 | 1.386 | 1.502 |
