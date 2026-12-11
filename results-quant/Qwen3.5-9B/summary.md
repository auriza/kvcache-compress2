# KV cache quantization + compression: Qwen3.5-9B

- Source: `kvc-Qwen3.5-9B.pt`, dtype bfloat16
- Layers: 32 total, 8 with KV cache (skipped: LinearAttentionLayer)
- Per head: 4 KV heads x 124 tokens x 256 channels
- Quantization: FP8 E4M3 with fp32 scale per token/channel; Q8_0 with fp16 scale per 32 values
- row = per token (quantize and store token-major), column = per channel (quantize and store channel-major)
- Ratio = original bytes / stored bytes (higher is better); error = relative L2 error of the dequantized tensor

## Overall

| Tensor | Quant | Layout | Quantized ratio | zstd -3 ratio | zstd -19 ratio | Bits/value (zstd -19) | Rel. error |
|---|---|---|---|---|---|---|---|
| key | fp8 | row | 1.969 | 2.320 | 2.317 | 6.91 | 2.520% |
| key | fp8 | column | 1.938 | 2.371 | 2.393 | 6.69 | 2.614% |
| key | q8_0 | row | 1.882 | 2.018 | 2.015 | 7.94 | 0.690% |
| key | q8_0 | column | 1.879 | 1.905 | 1.909 | 8.38 | 0.439% |
| value | fp8 | row | 1.969 | 2.317 | 2.316 | 6.91 | 2.404% |
| value | fp8 | column | 1.938 | 2.308 | 2.335 | 6.85 | 2.615% |
| value | q8_0 | row | 1.882 | 2.022 | 2.019 | 7.93 | 0.769% |
| value | q8_0 | column | 1.879 | 1.946 | 1.945 | 8.23 | 0.432% |

## Per layer: key (zstd -19 ratio / rel. error)

| Layer | Type | fp8 row | fp8 column | q8_0 row | q8_0 column |
|---|---|---|---|---|---|
| 3 | full | 2.328 / 2.520% | 2.389 / 2.621% | 2.007 / 0.688% | 1.911 / 0.439% |
| 7 | full | 2.320 / 2.530% | 2.383 / 2.606% | 2.012 / 0.673% | 1.911 / 0.451% |
| 11 | full | 2.310 / 2.491% | 2.378 / 2.603% | 2.048 / 0.750% | 1.911 / 0.441% |
| 15 | full | 2.303 / 2.517% | 2.394 / 2.636% | 2.051 / 0.727% | 1.906 / 0.429% |
| 19 | full | 2.317 / 2.525% | 2.410 / 2.612% | 2.024 / 0.697% | 1.904 / 0.431% |
| 23 | full | 2.304 / 2.539% | 2.402 / 2.622% | 2.007 / 0.666% | 1.908 / 0.434% |
| 27 | full | 2.310 / 2.486% | 2.384 / 2.610% | 1.992 / 0.677% | 1.911 / 0.446% |
| 31 | full | 2.345 / 2.551% | 2.405 / 2.601% | 1.982 / 0.629% | 1.907 / 0.442% |

## Per layer: value (zstd -19 ratio / rel. error)

| Layer | Type | fp8 row | fp8 column | q8_0 row | q8_0 column |
|---|---|---|---|---|---|
| 3 | full | 2.365 / 2.577% | 2.342 / 2.544% | 1.960 / 0.581% | 1.939 / 0.547% |
| 7 | full | 2.336 / 2.543% | 2.331 / 2.533% | 1.989 / 0.650% | 1.936 / 0.563% |
| 11 | full | 2.335 / 2.455% | 2.338 / 2.479% | 1.994 / 0.719% | 1.933 / 0.613% |
| 15 | full | 2.329 / 2.494% | 2.326 / 2.480% | 2.012 / 0.723% | 1.942 / 0.583% |
| 19 | full | 2.316 / 2.463% | 2.304 / 2.461% | 2.016 / 0.733% | 1.953 / 0.641% |
| 23 | full | 2.299 / 2.458% | 2.288 / 2.470% | 2.024 / 0.754% | 1.978 / 0.626% |
| 27 | full | 2.286 / 1.748% | 2.276 / 2.606% | 2.073 / 1.053% | 1.975 / 0.470% |
| 31 | full | 2.262 / 2.607% | 2.490 / 2.651% | 2.089 / 0.631% | 1.903 / 0.358% |
