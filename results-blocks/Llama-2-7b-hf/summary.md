# Block size and dictionary: Llama-2-7b-hf

- dtype float16, 32 KV layers, per-head file size 32256 bytes
- Dictionary training layers: 1, 5, 9, 13, 17, 21, 25, 29; dictionary size 16384 bytes; all ratios below are on the other layers
- Ratio = raw bytes / compressed bytes (dictionary not counted)

## zstd -3

| Tensor | Variant | Per head | Per head + dict | Per layer | Per layer + dict | Best gain vs per head |
|---|---|---|---|---|---|---|
| key | per token, no shuffle | 1.074 | 1.075 | 1.074 | 1.074 | +0.02% |
| key | per token, byte shuffle | 1.075 | 1.075 | 1.104 | 1.104 | +2.71% |
| key | per channel, no shuffle | 1.074 | 1.075 | 1.074 | 1.074 | +0.02% |
| key | per channel, byte shuffle | 1.076 | 1.080 | 1.111 | 1.111 | +3.30% |
| value | per token, no shuffle | 1.107 | 1.106 | 1.107 | 1.107 | +0.03% |
| value | per token, byte shuffle | 1.107 | 1.106 | 1.138 | 1.138 | +2.89% |
| value | per channel, no shuffle | 1.093 | 1.090 | 1.094 | 1.094 | +0.01% |
| value | per channel, byte shuffle | 1.089 | 1.088 | 1.119 | 1.119 | +2.77% |

## zstd -19

| Tensor | Variant | Per head | Per head + dict | Per layer | Per layer + dict | Best gain vs per head |
|---|---|---|---|---|---|---|
| key | per token, no shuffle | 1.073 | 1.074 | 1.074 | 1.075 | +0.22% |
| key | per token, byte shuffle | 1.078 | 1.076 | 1.079 | 1.075 | +0.18% |
| key | per channel, no shuffle | 1.073 | 1.075 | 1.075 | 1.075 | +0.19% |
| key | per channel, byte shuffle | 1.103 | 1.103 | 1.113 | 1.113 | +0.95% |
| value | per token, no shuffle | 1.105 | 1.106 | 1.107 | 1.108 | +0.24% |
| value | per token, byte shuffle | 1.106 | 1.105 | 1.088 | 1.064 | -0.14% |
| value | per channel, no shuffle | 1.094 | 1.096 | 1.096 | 1.097 | +0.24% |
| value | per channel, byte shuffle | 1.096 | 1.093 | 1.094 | 1.082 | -0.22% |
