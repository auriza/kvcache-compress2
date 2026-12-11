# KV cache compression summary: gpt2

- Source: `kvc-gpt2.pt`, dtype float32
- Layers: 12 total, 12 with KV cache
- Per head: 12 KV heads x 125 tokens x 64 channels
- Zstd level 19, LZMA (xz) preset 9
- Layout: row = per token (token-major), column = per channel (channel-major)
- Shuffle: plain, byte (plain = no shuffle)
- Ratio = raw bytes / compressed bytes (higher is better)

## Overall

| Tensor | Layout | Shuffle | Zstd ratio | LZMA ratio |
|---|---|---|---|---|
| key | row | plain | 1.075 | 1.072 |
| key | row | byte | 1.197 | 1.202 |
| key | column | plain | 1.075 | 1.105 |
| key | column | byte | 1.219 | 1.216 |
| value | row | plain | 1.077 | 1.075 |
| value | row | byte | 1.203 | 1.210 |
| value | column | plain | 1.077 | 1.094 |
| value | column | byte | 1.207 | 1.210 |

## Per layer: key

| Layer | Type | zstd row plain | zstd row byte | zstd column plain | zstd column byte | lzma row plain | lzma row byte | lzma column plain | lzma column byte |
|---|---|---|---|---|---|---|---|---|---|
| 0 | full | 1.078 | 1.209 | 1.078 | 1.225 | 1.076 | 1.217 | 1.108 | 1.223 |
| 1 | full | 1.075 | 1.200 | 1.075 | 1.222 | 1.072 | 1.210 | 1.108 | 1.220 |
| 2 | full | 1.077 | 1.204 | 1.077 | 1.235 | 1.073 | 1.210 | 1.127 | 1.235 |
| 3 | full | 1.073 | 1.206 | 1.073 | 1.235 | 1.070 | 1.212 | 1.135 | 1.233 |
| 4 | full | 1.074 | 1.199 | 1.074 | 1.225 | 1.071 | 1.205 | 1.110 | 1.222 |
| 5 | full | 1.074 | 1.197 | 1.074 | 1.218 | 1.069 | 1.202 | 1.101 | 1.215 |
| 6 | full | 1.073 | 1.193 | 1.073 | 1.217 | 1.068 | 1.198 | 1.094 | 1.213 |
| 7 | full | 1.074 | 1.191 | 1.074 | 1.215 | 1.069 | 1.193 | 1.096 | 1.210 |
| 8 | full | 1.075 | 1.190 | 1.075 | 1.214 | 1.070 | 1.192 | 1.105 | 1.209 |
| 9 | full | 1.076 | 1.189 | 1.076 | 1.210 | 1.070 | 1.192 | 1.085 | 1.206 |
| 10 | full | 1.076 | 1.193 | 1.076 | 1.210 | 1.076 | 1.195 | 1.097 | 1.207 |
| 11 | full | 1.078 | 1.195 | 1.078 | 1.210 | 1.076 | 1.197 | 1.095 | 1.206 |

## Per layer: value

| Layer | Type | zstd row plain | zstd row byte | zstd column plain | zstd column byte | lzma row plain | lzma row byte | lzma column plain | lzma column byte |
|---|---|---|---|---|---|---|---|---|---|
| 0 | full | 1.076 | 1.222 | 1.076 | 1.221 | 1.079 | 1.233 | 1.106 | 1.225 |
| 1 | full | 1.075 | 1.208 | 1.075 | 1.214 | 1.073 | 1.220 | 1.107 | 1.221 |
| 2 | full | 1.074 | 1.215 | 1.074 | 1.217 | 1.074 | 1.227 | 1.100 | 1.225 |
| 3 | full | 1.076 | 1.214 | 1.076 | 1.214 | 1.073 | 1.223 | 1.087 | 1.222 |
| 4 | full | 1.076 | 1.208 | 1.076 | 1.209 | 1.077 | 1.219 | 1.087 | 1.217 |
| 5 | full | 1.077 | 1.204 | 1.077 | 1.210 | 1.075 | 1.211 | 1.098 | 1.213 |
| 6 | full | 1.078 | 1.198 | 1.078 | 1.204 | 1.077 | 1.205 | 1.100 | 1.206 |
| 7 | full | 1.077 | 1.195 | 1.077 | 1.201 | 1.075 | 1.197 | 1.083 | 1.201 |
| 8 | full | 1.078 | 1.193 | 1.078 | 1.199 | 1.076 | 1.199 | 1.091 | 1.199 |
| 9 | full | 1.078 | 1.193 | 1.078 | 1.197 | 1.075 | 1.197 | 1.096 | 1.199 |
| 10 | full | 1.077 | 1.194 | 1.077 | 1.198 | 1.074 | 1.199 | 1.084 | 1.199 |
| 11 | full | 1.077 | 1.191 | 1.077 | 1.196 | 1.073 | 1.193 | 1.085 | 1.195 |
