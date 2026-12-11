# KV cache compression summary: Qwen3.5-9B

- Source: `kvc-Qwen3.5-9B.pt`, dtype bfloat16
- Layers: 32 total, 8 with KV cache (skipped: LinearAttentionLayer)
- Per head: 4 KV heads x 124 tokens x 256 channels
- Zstd level 19, LZMA (xz) preset 9
- Layout: row = per token (token-major), column = per channel (channel-major)
- Shuffle: plain, byte (plain = no shuffle)
- Ratio = raw bytes / compressed bytes (higher is better)

## Overall

| Tensor | Layout | Shuffle | Zstd ratio | LZMA ratio |
|---|---|---|---|---|
| key | row | plain | 1.266 | 1.325 |
| key | row | byte | 1.405 | 1.414 |
| key | column | plain | 1.295 | 1.356 |
| key | column | byte | 1.472 | 1.477 |
| value | row | plain | 1.263 | 1.336 |
| value | row | byte | 1.401 | 1.424 |
| value | column | plain | 1.278 | 1.357 |
| value | column | byte | 1.438 | 1.443 |

## Per layer: key

| Layer | Type | zstd row plain | zstd row byte | zstd column plain | zstd column byte | lzma row plain | lzma row byte | lzma column plain | lzma column byte |
|---|---|---|---|---|---|---|---|---|---|
| 3 | full | 1.270 | 1.411 | 1.294 | 1.466 | 1.331 | 1.416 | 1.364 | 1.471 |
| 7 | full | 1.268 | 1.408 | 1.291 | 1.465 | 1.327 | 1.414 | 1.350 | 1.467 |
| 11 | full | 1.267 | 1.403 | 1.287 | 1.461 | 1.326 | 1.412 | 1.350 | 1.466 |
| 15 | full | 1.265 | 1.401 | 1.297 | 1.475 | 1.319 | 1.411 | 1.357 | 1.483 |
| 19 | full | 1.265 | 1.406 | 1.306 | 1.486 | 1.326 | 1.416 | 1.361 | 1.491 |
| 23 | full | 1.257 | 1.398 | 1.297 | 1.477 | 1.319 | 1.411 | 1.353 | 1.483 |
| 27 | full | 1.262 | 1.400 | 1.287 | 1.463 | 1.323 | 1.413 | 1.350 | 1.472 |
| 31 | full | 1.270 | 1.411 | 1.305 | 1.484 | 1.330 | 1.420 | 1.361 | 1.488 |

## Per layer: value

| Layer | Type | zstd row plain | zstd row byte | zstd column plain | zstd column byte | lzma row plain | lzma row byte | lzma column plain | lzma column byte |
|---|---|---|---|---|---|---|---|---|---|
| 3 | full | 1.272 | 1.415 | 1.281 | 1.436 | 1.368 | 1.453 | 1.377 | 1.444 |
| 7 | full | 1.268 | 1.407 | 1.278 | 1.442 | 1.355 | 1.442 | 1.367 | 1.449 |
| 11 | full | 1.268 | 1.407 | 1.282 | 1.441 | 1.355 | 1.440 | 1.367 | 1.449 |
| 15 | full | 1.266 | 1.406 | 1.271 | 1.434 | 1.348 | 1.427 | 1.358 | 1.438 |
| 19 | full | 1.269 | 1.404 | 1.274 | 1.432 | 1.335 | 1.417 | 1.344 | 1.433 |
| 23 | full | 1.263 | 1.398 | 1.267 | 1.417 | 1.322 | 1.404 | 1.334 | 1.417 |
| 27 | full | 1.258 | 1.391 | 1.264 | 1.412 | 1.307 | 1.396 | 1.324 | 1.413 |
| 31 | full | 1.242 | 1.381 | 1.307 | 1.491 | 1.297 | 1.413 | 1.386 | 1.502 |
