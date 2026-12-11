# Block size and dictionary: gpt2

- dtype float32, 12 KV layers, per-head file size 32000 bytes
- Dictionary training layers: 1, 5, 9; dictionary size 16384 bytes; all ratios below are on the other layers
- Ratio = raw bytes / compressed bytes (dictionary not counted)

## zstd -3

| Tensor | Variant | Per head | Per head + dict | Per layer | Per layer + dict | Best gain vs per head |
|---|---|---|---|---|---|---|
| key | per token, no shuffle | 1.077 | 1.077 | 1.075 | 1.075 | -0.01% |
| key | per token, byte shuffle | 1.105 | 1.149 | 1.151 | 1.164 | +5.30% |
| key | per channel, no shuffle | 1.077 | 1.077 | 1.075 | 1.075 | -0.01% |
| key | per channel, byte shuffle | 1.169 | 1.181 | 1.192 | 1.193 | +2.09% |
| value | per token, no shuffle | 1.078 | 1.078 | 1.078 | 1.078 | -0.01% |
| value | per token, byte shuffle | 1.102 | 1.155 | 1.163 | 1.177 | +6.78% |
| value | per channel, no shuffle | 1.078 | 1.078 | 1.078 | 1.078 | -0.01% |
| value | per channel, byte shuffle | 1.127 | 1.161 | 1.172 | 1.179 | +4.63% |

## zstd -19

| Tensor | Variant | Per head | Per head + dict | Per layer | Per layer + dict | Best gain vs per head |
|---|---|---|---|---|---|---|
| key | per token, no shuffle | 1.075 | 1.076 | 1.075 | 1.074 | +0.08% |
| key | per token, byte shuffle | 1.198 | 1.197 | 1.198 | 1.199 | +0.11% |
| key | per channel, no shuffle | 1.075 | 1.076 | 1.075 | 1.074 | +0.08% |
| key | per channel, byte shuffle | 1.221 | 1.219 | 1.222 | 1.222 | +0.11% |
| value | per token, no shuffle | 1.077 | 1.078 | 1.077 | 1.078 | +0.08% |
| value | per token, byte shuffle | 1.203 | 1.204 | 1.205 | 1.205 | +0.18% |
| value | per channel, no shuffle | 1.077 | 1.078 | 1.077 | 1.078 | +0.08% |
| value | per channel, byte shuffle | 1.206 | 1.203 | 1.208 | 1.207 | +0.14% |
