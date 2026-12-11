# KV cache compression summary: gemma-4-E4B

- Source: `kvc-gemma-4-E4B.pt`, dtype bfloat16
- Layers: 42 total, 24 with KV cache (skipped: DummyLayer)
- Per head: full: 2 KV heads x 125 tokens x 512 channels; sliding: 2 KV heads x 125 tokens x 256 channels
- Zstd level 19, LZMA (xz) preset 9
- Layout: row = per token (token-major), column = per channel (channel-major)
- Shuffle: plain, byte (plain = no shuffle)
- Ratio = raw bytes / compressed bytes (higher is better)

## Overall

| Tensor | Layout | Shuffle | Zstd ratio | LZMA ratio |
|---|---|---|---|---|
| key | row | plain | 1.272 | 1.368 |
| key | row | byte | 1.415 | 1.451 |
| key | column | plain | 1.304 | 1.388 |
| key | column | byte | 1.465 | 1.478 |
| value | row | plain | 1.298 | 1.378 |
| value | row | byte | 1.447 | 1.459 |
| value | column | plain | 1.304 | 1.387 |
| value | column | byte | 1.478 | 1.487 |

## By layer type

| Layer type | Tensor | Layout | Shuffle | Zstd ratio | LZMA ratio |
|---|---|---|---|---|---|
| sliding | key | row | plain | 1.271 | 1.368 |
| sliding | key | row | byte | 1.415 | 1.451 |
| sliding | key | column | plain | 1.305 | 1.388 |
| sliding | key | column | byte | 1.467 | 1.479 |
| sliding | value | row | plain | 1.305 | 1.384 |
| sliding | value | row | byte | 1.456 | 1.466 |
| sliding | value | column | plain | 1.306 | 1.390 |
| sliding | value | column | byte | 1.482 | 1.488 |
| full | key | row | plain | 1.274 | 1.367 |
| full | key | row | byte | 1.414 | 1.453 |
| full | key | column | plain | 1.301 | 1.386 |
| full | key | column | byte | 1.461 | 1.477 |
| full | value | row | plain | 1.281 | 1.361 |
| full | value | row | byte | 1.427 | 1.443 |
| full | value | column | plain | 1.300 | 1.379 |
| full | value | column | byte | 1.469 | 1.485 |

## Per layer: key

| Layer | Type | zstd row plain | zstd row byte | zstd column plain | zstd column byte | lzma row plain | lzma row byte | lzma column plain | lzma column byte |
|---|---|---|---|---|---|---|---|---|---|
| 0 | sliding | 1.291 | 1.459 | 1.307 | 1.469 | 1.422 | 1.517 | 1.404 | 1.494 |
| 1 | sliding | 1.272 | 1.426 | 1.310 | 1.487 | 1.369 | 1.459 | 1.398 | 1.510 |
| 2 | sliding | 1.275 | 1.416 | 1.319 | 1.477 | 1.374 | 1.443 | 1.395 | 1.485 |
| 3 | sliding | 1.275 | 1.415 | 1.314 | 1.470 | 1.377 | 1.456 | 1.391 | 1.480 |
| 4 | sliding | 1.277 | 1.418 | 1.316 | 1.482 | 1.375 | 1.441 | 1.395 | 1.490 |
| 5 | full | 1.282 | 1.420 | 1.304 | 1.464 | 1.372 | 1.462 | 1.389 | 1.476 |
| 6 | sliding | 1.274 | 1.417 | 1.311 | 1.467 | 1.376 | 1.460 | 1.392 | 1.474 |
| 7 | sliding | 1.274 | 1.419 | 1.300 | 1.473 | 1.374 | 1.452 | 1.391 | 1.477 |
| 8 | sliding | 1.277 | 1.420 | 1.318 | 1.485 | 1.379 | 1.450 | 1.398 | 1.494 |
| 9 | sliding | 1.273 | 1.415 | 1.307 | 1.477 | 1.372 | 1.446 | 1.393 | 1.490 |
| 10 | sliding | 1.277 | 1.418 | 1.317 | 1.472 | 1.377 | 1.454 | 1.390 | 1.481 |
| 11 | full | 1.275 | 1.417 | 1.305 | 1.464 | 1.371 | 1.463 | 1.388 | 1.478 |
| 12 | sliding | 1.272 | 1.415 | 1.313 | 1.470 | 1.371 | 1.448 | 1.390 | 1.477 |
| 13 | sliding | 1.268 | 1.412 | 1.302 | 1.460 | 1.360 | 1.453 | 1.385 | 1.472 |
| 14 | sliding | 1.265 | 1.406 | 1.297 | 1.455 | 1.352 | 1.441 | 1.381 | 1.461 |
| 15 | sliding | 1.267 | 1.408 | 1.293 | 1.449 | 1.357 | 1.446 | 1.377 | 1.464 |
| 16 | sliding | 1.268 | 1.410 | 1.295 | 1.455 | 1.360 | 1.442 | 1.381 | 1.472 |
| 17 | full | 1.266 | 1.412 | 1.300 | 1.458 | 1.362 | 1.446 | 1.384 | 1.475 |
| 18 | sliding | 1.264 | 1.403 | 1.295 | 1.454 | 1.355 | 1.442 | 1.378 | 1.466 |
| 19 | sliding | 1.267 | 1.406 | 1.301 | 1.460 | 1.358 | 1.436 | 1.382 | 1.469 |
| 20 | sliding | 1.270 | 1.410 | 1.306 | 1.469 | 1.362 | 1.448 | 1.388 | 1.478 |
| 21 | sliding | 1.269 | 1.408 | 1.307 | 1.465 | 1.361 | 1.450 | 1.386 | 1.485 |
| 22 | sliding | 1.257 | 1.394 | 1.279 | 1.439 | 1.342 | 1.428 | 1.368 | 1.460 |
| 23 | full | 1.271 | 1.409 | 1.293 | 1.459 | 1.361 | 1.440 | 1.384 | 1.481 |

## Per layer: value

| Layer | Type | zstd row plain | zstd row byte | zstd column plain | zstd column byte | lzma row plain | lzma row byte | lzma column plain | lzma column byte |
|---|---|---|---|---|---|---|---|---|---|
| 0 | sliding | 1.925 | 2.120 | 1.370 | 1.457 | 2.046 | 2.133 | 1.549 | 1.496 |
| 1 | sliding | 1.286 | 1.443 | 1.303 | 1.489 | 1.363 | 1.458 | 1.386 | 1.492 |
| 2 | sliding | 1.285 | 1.429 | 1.296 | 1.477 | 1.363 | 1.433 | 1.379 | 1.476 |
| 3 | sliding | 1.283 | 1.425 | 1.285 | 1.449 | 1.359 | 1.426 | 1.368 | 1.448 |
| 4 | sliding | 1.281 | 1.425 | 1.290 | 1.456 | 1.359 | 1.424 | 1.368 | 1.456 |
| 5 | full | 1.287 | 1.431 | 1.311 | 1.483 | 1.366 | 1.445 | 1.383 | 1.498 |
| 6 | sliding | 1.289 | 1.463 | 1.352 | 1.562 | 1.368 | 1.522 | 1.434 | 1.580 |
| 7 | sliding | 1.278 | 1.432 | 1.307 | 1.490 | 1.361 | 1.439 | 1.384 | 1.499 |
| 8 | sliding | 1.283 | 1.424 | 1.293 | 1.472 | 1.357 | 1.427 | 1.374 | 1.475 |
| 9 | sliding | 1.283 | 1.425 | 1.296 | 1.465 | 1.360 | 1.425 | 1.371 | 1.465 |
| 10 | sliding | 1.283 | 1.426 | 1.294 | 1.469 | 1.359 | 1.427 | 1.372 | 1.471 |
| 11 | full | 1.278 | 1.425 | 1.297 | 1.464 | 1.358 | 1.442 | 1.379 | 1.485 |
| 12 | sliding | 1.285 | 1.439 | 1.316 | 1.514 | 1.362 | 1.463 | 1.399 | 1.523 |
| 13 | sliding | 1.284 | 1.434 | 1.299 | 1.480 | 1.360 | 1.443 | 1.381 | 1.482 |
| 14 | sliding | 1.285 | 1.433 | 1.308 | 1.487 | 1.362 | 1.446 | 1.385 | 1.491 |
| 15 | sliding | 1.288 | 1.438 | 1.323 | 1.512 | 1.363 | 1.465 | 1.398 | 1.520 |
| 16 | sliding | 1.281 | 1.432 | 1.306 | 1.489 | 1.362 | 1.445 | 1.382 | 1.500 |
| 17 | full | 1.280 | 1.426 | 1.302 | 1.471 | 1.359 | 1.441 | 1.379 | 1.490 |
| 18 | sliding | 1.283 | 1.427 | 1.297 | 1.471 | 1.361 | 1.429 | 1.373 | 1.472 |
| 19 | sliding | 1.284 | 1.429 | 1.297 | 1.480 | 1.362 | 1.432 | 1.380 | 1.485 |
| 20 | sliding | 1.284 | 1.429 | 1.297 | 1.480 | 1.360 | 1.430 | 1.376 | 1.480 |
| 21 | sliding | 1.285 | 1.432 | 1.300 | 1.485 | 1.362 | 1.441 | 1.384 | 1.487 |
| 22 | sliding | 1.281 | 1.429 | 1.290 | 1.465 | 1.361 | 1.432 | 1.373 | 1.464 |
| 23 | full | 1.280 | 1.425 | 1.291 | 1.458 | 1.361 | 1.444 | 1.374 | 1.468 |
