# Block size and dictionary: K2-Horizon-7B

- dtype bfloat16, 36 KV layers, per-head file size 256 bytes
- Dictionary training layers: 1, 5, 9, 13, 17, 21, 25, 29, 33; dictionary size 4608 bytes; all ratios below are on the other layers
- Ratio = raw bytes / compressed bytes (dictionary not counted)

## zstd -3

| Tensor | Variant | Per head | Per head + dict | Per layer | Per layer + dict | Best gain vs per head |
|---|---|---|---|---|---|---|
| key | per token, no shuffle | 0.987 | 1.151 | 1.223 | 1.238 | +25.41% |
| key | per token, byte shuffle | 1.005 | 1.126 | 1.210 | 1.239 | +23.25% |
| key | per channel, no shuffle | 0.987 | 1.151 | 1.223 | 1.238 | +25.41% |
| key | per channel, byte shuffle | 1.005 | 1.126 | 1.210 | 1.239 | +23.25% |
| value | per token, no shuffle | 0.990 | 1.149 | 1.225 | 1.236 | +24.86% |
| value | per token, byte shuffle | 1.006 | 1.119 | 1.211 | 1.236 | +22.78% |
| value | per channel, no shuffle | 0.990 | 1.149 | 1.225 | 1.236 | +24.86% |
| value | per channel, byte shuffle | 1.006 | 1.119 | 1.211 | 1.236 | +22.78% |

## zstd -19

| Tensor | Variant | Per head | Per head + dict | Per layer | Per layer + dict | Best gain vs per head |
|---|---|---|---|---|---|---|
| key | per token, no shuffle | 1.013 | 1.151 | 1.219 | 1.238 | +22.17% |
| key | per token, byte shuffle | 1.030 | 1.170 | 1.231 | 1.289 | +25.21% |
| key | per channel, no shuffle | 1.013 | 1.151 | 1.219 | 1.238 | +22.17% |
| key | per channel, byte shuffle | 1.030 | 1.170 | 1.231 | 1.289 | +25.21% |
| value | per token, no shuffle | 1.013 | 1.146 | 1.220 | 1.234 | +21.79% |
| value | per token, byte shuffle | 1.030 | 1.166 | 1.234 | 1.289 | +25.08% |
| value | per channel, no shuffle | 1.013 | 1.146 | 1.220 | 1.234 | +21.79% |
| value | per channel, byte shuffle | 1.030 | 1.166 | 1.234 | 1.289 | +25.08% |
