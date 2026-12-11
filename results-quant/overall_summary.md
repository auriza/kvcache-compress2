# KV cache quantization + compression: all models

- Quantization: FP8 E4M3 with fp32 scale per token/channel; Q8_0 (llama.cpp) with fp16 scale per 32 values
- row = per token (quantize and store token-major), column = per channel (quantize and store channel-major)
- Compression: zstd -3 and zstd -19 on each quantized per-head file
- Ratio = original bytes / stored bytes, scales included (higher is better)
- Zstd gain = quantized bytes / compressed bytes
- Error = relative L2 error of the dequantized tensor (lower is better)
- Per-model details: `<model>/summary.md` and `<model>/chart.png`
- Interpretation: see [findings.md](findings.md)

## Models

| Model | dtype | KV layers / total | Per head shape |
|---|---|---|---|
| gemma-4-12B | bfloat16 | 48 / 48 | full: 1 KV heads x 125 tokens x 512 channels; sliding: 8 KV heads x 125 tokens x 256 channels |
| gemma-4-E4B | bfloat16 | 24 / 42 | full: 2 KV heads x 125 tokens x 512 channels; sliding: 2 KV heads x 125 tokens x 256 channels |
| gpt-oss-20b | bfloat16 | 24 / 24 | full: 8 KV heads x 124 tokens x 64 channels; sliding: 8 KV heads x 124 tokens x 64 channels |
| gpt2 | float32 | 12 / 12 | 12 KV heads x 125 tokens x 64 channels |
| K2-Horizon-7B | bfloat16 | 36 / 36 | 8 KV heads x 1 tokens x 128 channels |
| Llama-2-7b-hf | float16 | 32 / 32 | 32 KV heads x 126 tokens x 128 channels |
| Llama-3.1-8B-Instruct | bfloat16 | 32 / 32 | 8 KV heads x 125 tokens x 128 channels |
| Qwen3.5-9B | bfloat16 | 8 / 32 | 4 KV heads x 124 tokens x 256 channels |

## Key: ratio vs original (quantized / zstd -3 / zstd -19)

| Model | fp8 row | fp8 column | q8_0 row | q8_0 column |
|---|---|---|---|---|
| gemma-4-12B | 1.970 / 2.305 / 2.304 | 1.938 / 2.358 / 2.379 | 1.882 / 1.996 / 1.994 | 1.880 / 1.917 / 1.919 |
| gemma-4-E4B | 1.974 / 2.350 / 2.348 | 1.938 / 2.373 / 2.387 | 1.882 / 1.946 / 1.946 | 1.880 / 1.913 / 1.915 |
| gpt-oss-20b | 1.882 / 2.158 / 2.183 | 1.938 / 2.362 / 2.391 | 1.882 / 2.261 / 2.264 | 1.879 / 1.880 / 1.897 |
| gpt2 | 3.765 / 4.370 / 4.436 | 3.876 / 4.937 / 5.054 | 3.765 / 4.057 / 4.074 | 3.759 / 3.755 / 3.770 |
| K2-Horizon-7B | 1.939 / 1.816 / 1.816 | 0.400 / 0.552 / 0.642 | 1.882 / 1.766 / 1.766 | 0.667 / 0.741 / 0.752 |
| Llama-2-7b-hf | 1.939 / 2.265 / 2.284 | 1.938 / 2.334 / 2.372 | 1.882 / 2.040 / 2.038 | 1.881 / 1.897 / 1.907 |
| Llama-3.1-8B-Instruct | 1.939 / 2.310 / 2.319 | 1.938 / 2.363 / 2.399 | 1.882 / 2.018 / 2.015 | 1.880 / 1.889 / 1.903 |
| Qwen3.5-9B | 1.969 / 2.320 / 2.317 | 1.938 / 2.372 / 2.393 | 1.882 / 2.018 / 2.015 | 1.879 / 1.905 / 1.909 |

## Key: Zstd gain on quantized data (zstd -3 / zstd -19)

| Model | fp8 row | fp8 column | q8_0 row | q8_0 column |
|---|---|---|---|---|
| gemma-4-12B | 1.170 / 1.169 | 1.217 / 1.228 | 1.060 / 1.059 | 1.020 / 1.021 |
| gemma-4-E4B | 1.191 / 1.190 | 1.224 / 1.232 | 1.034 / 1.034 | 1.018 / 1.019 |
| gpt-oss-20b | 1.146 / 1.160 | 1.219 / 1.234 | 1.201 / 1.203 | 1.000 / 1.010 |
| gpt2 | 1.161 / 1.178 | 1.274 / 1.304 | 1.078 / 1.082 | 0.999 / 1.003 |
| K2-Horizon-7B | 0.936 / 0.936 | 1.380 / 1.605 | 0.938 / 0.938 | 1.111 / 1.128 |
| Llama-2-7b-hf | 1.168 / 1.177 | 1.204 / 1.224 | 1.084 / 1.083 | 1.009 / 1.014 |
| Llama-3.1-8B-Instruct | 1.191 / 1.196 | 1.219 / 1.238 | 1.072 / 1.071 | 1.005 / 1.013 |
| Qwen3.5-9B | 1.178 / 1.177 | 1.224 / 1.235 | 1.072 / 1.071 | 1.014 / 1.016 |

## Key: bits per value after zstd -19 / relative error

| Model | fp8 row | fp8 column | q8_0 row | q8_0 column |
|---|---|---|---|---|
| gemma-4-12B | 6.95 / 2.512% | 6.72 / 2.610% | 8.02 / 0.654% | 8.34 / 0.447% |
| gemma-4-E4B | 6.81 / 2.586% | 6.70 / 2.612% | 8.22 / 0.535% | 8.36 / 0.451% |
| gpt-oss-20b | 7.33 / 1.732% | 6.69 / 2.601% | 7.07 / 1.039% | 8.44 / 0.327% |
| gpt2 | 7.21 / 2.426% | 6.33 / 2.581% | 7.86 / 0.636% | 8.49 / 0.323% |
| K2-Horizon-7B | 8.81 / 2.279% | 24.93 / 0.000% | 9.06 / 0.566% | 21.28 / 0.019% |
| Llama-2-7b-hf | 7.01 / 2.128% | 6.75 / 2.570% | 7.85 / 0.865% | 8.39 / 0.377% |
| Llama-3.1-8B-Instruct | 6.90 / 2.318% | 6.67 / 2.603% | 7.94 / 0.757% | 8.41 / 0.397% |
| Qwen3.5-9B | 6.91 / 2.520% | 6.69 / 2.614% | 7.94 / 0.690% | 8.38 / 0.439% |

## Value: ratio vs original (quantized / zstd -3 / zstd -19)

| Model | fp8 row | fp8 column | q8_0 row | q8_0 column |
|---|---|---|---|---|
| gemma-4-12B | 1.970 / 2.330 / 2.329 | 1.938 / 2.346 / 2.347 | 1.882 / 2.019 / 2.015 | 1.880 / 1.944 / 1.942 |
| gemma-4-E4B | 1.974 / 2.425 / 2.421 | 1.938 / 2.406 / 2.413 | 1.882 / 1.973 / 1.971 | 1.880 / 1.906 / 1.913 |
| gpt-oss-20b | 1.882 / 2.306 / 2.338 | 1.938 / 2.337 / 2.351 | 1.882 / 1.978 / 1.978 | 1.879 / 1.933 / 1.936 |
| gpt2 | 3.765 / 4.426 / 4.606 | 3.876 / 4.779 / 4.924 | 3.765 / 3.953 / 4.000 | 3.759 / 3.776 / 3.822 |
| K2-Horizon-7B | 1.939 / 1.816 / 1.816 | 0.400 / 0.552 / 0.646 | 1.882 / 1.766 / 1.766 | 0.667 / 0.742 / 0.754 |
| Llama-2-7b-hf | 1.939 / 2.349 / 2.365 | 1.938 / 2.315 / 2.334 | 1.882 / 1.995 / 1.994 | 1.881 / 1.944 / 1.944 |
| Llama-3.1-8B-Instruct | 1.939 / 2.334 / 2.346 | 1.938 / 2.318 / 2.330 | 1.882 / 1.990 / 1.988 | 1.880 / 1.947 / 1.945 |
| Qwen3.5-9B | 1.969 / 2.317 / 2.316 | 1.938 / 2.308 / 2.335 | 1.882 / 2.022 / 2.019 | 1.879 / 1.946 / 1.945 |

## Value: Zstd gain on quantized data (zstd -3 / zstd -19)

| Model | fp8 row | fp8 column | q8_0 row | q8_0 column |
|---|---|---|---|---|
| gemma-4-12B | 1.183 / 1.182 | 1.211 / 1.211 | 1.072 / 1.071 | 1.034 / 1.033 |
| gemma-4-E4B | 1.229 / 1.227 | 1.242 / 1.245 | 1.048 / 1.047 | 1.014 / 1.018 |
| gpt-oss-20b | 1.225 / 1.242 | 1.206 / 1.213 | 1.051 / 1.051 | 1.029 / 1.030 |
| gpt2 | 1.176 / 1.224 | 1.233 / 1.270 | 1.050 / 1.063 | 1.004 / 1.017 |
| K2-Horizon-7B | 0.936 / 0.936 | 1.381 / 1.616 | 0.938 / 0.938 | 1.113 / 1.131 |
| Llama-2-7b-hf | 1.211 / 1.220 | 1.194 / 1.204 | 1.060 / 1.059 | 1.034 / 1.034 |
| Llama-3.1-8B-Instruct | 1.204 / 1.210 | 1.196 / 1.202 | 1.057 / 1.056 | 1.036 / 1.035 |
| Qwen3.5-9B | 1.177 / 1.176 | 1.191 / 1.205 | 1.074 / 1.073 | 1.036 / 1.035 |

## Value: bits per value after zstd -19 / relative error

| Model | fp8 row | fp8 column | q8_0 row | q8_0 column |
|---|---|---|---|---|
| gemma-4-12B | 6.87 / 2.126% | 6.82 / 2.586% | 7.94 / 0.887% | 8.24 / 0.463% |
| gemma-4-E4B | 6.61 / 2.614% | 6.63 / 2.614% | 8.12 / 0.535% | 8.37 / 0.453% |
| gpt-oss-20b | 6.84 / 2.492% | 6.81 / 2.565% | 8.09 / 0.547% | 8.26 / 0.521% |
| gpt2 | 6.95 / 2.453% | 6.50 / 2.550% | 8.00 / 0.592% | 8.37 / 0.460% |
| K2-Horizon-7B | 8.81 / 2.358% | 24.75 / 0.000% | 9.06 / 0.734% | 21.22 / 0.021% |
| Llama-2-7b-hf | 6.76 / 2.548% | 6.85 / 2.567% | 8.03 / 0.563% | 8.23 / 0.526% |
| Llama-3.1-8B-Instruct | 6.82 / 2.517% | 6.87 / 2.564% | 8.05 / 0.601% | 8.23 / 0.535% |
| Qwen3.5-9B | 6.91 / 2.404% | 6.85 / 2.615% | 7.92 / 0.769% | 8.23 / 0.432% |

![ratios](overall_ratio.png)

![ratios with non-quantized](overall_ratio_with_unquantized.png)

![error](overall_error.png)

![size vs error](overall_tradeoff.png)
