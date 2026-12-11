# KV cache compression summary: gpt2

- Source: `kvc-gpt2.pt`, dtype float32
- Layers: 12 total, 12 with KV cache
- Per head: 12 KV heads x 125 tokens x 64 channels
- Zstd level 3, LZMA (xz) preset 6
- Layout: row = per token (token-major), column = per channel (channel-major)
- Shuffle: plain, byte (plain = no shuffle)
- Ratio = raw bytes / compressed bytes (higher is better)

## Overall

| Tensor | Layout | Shuffle | Zstd ratio | LZMA ratio |
|---|---|---|---|---|
| key | row | plain | 1.077 | 1.072 |
| key | row | byte | 1.104 | 1.202 |
| key | column | plain | 1.077 | 1.105 |
| key | column | byte | 1.167 | 1.216 |
| value | row | plain | 1.078 | 1.075 |
| value | row | byte | 1.100 | 1.210 |
| value | column | plain | 1.078 | 1.094 |
| value | column | byte | 1.128 | 1.210 |

## Per layer: key

| Layer | Type | zstd row plain | zstd row byte | zstd column plain | zstd column byte | lzma row plain | lzma row byte | lzma column plain | lzma column byte |
|---|---|---|---|---|---|---|---|---|---|
| 0 | full | 1.079 | 1.118 | 1.079 | 1.170 | 1.076 | 1.217 | 1.108 | 1.223 |
| 1 | full | 1.077 | 1.089 | 1.077 | 1.169 | 1.072 | 1.210 | 1.108 | 1.220 |
| 2 | full | 1.078 | 1.118 | 1.078 | 1.192 | 1.073 | 1.210 | 1.127 | 1.235 |
| 3 | full | 1.075 | 1.103 | 1.075 | 1.192 | 1.070 | 1.212 | 1.135 | 1.233 |
| 4 | full | 1.075 | 1.096 | 1.075 | 1.176 | 1.071 | 1.205 | 1.110 | 1.222 |
| 5 | full | 1.075 | 1.105 | 1.075 | 1.163 | 1.069 | 1.202 | 1.101 | 1.215 |
| 6 | full | 1.075 | 1.096 | 1.075 | 1.163 | 1.068 | 1.198 | 1.094 | 1.213 |
| 7 | full | 1.076 | 1.104 | 1.076 | 1.158 | 1.069 | 1.193 | 1.096 | 1.210 |
| 8 | full | 1.076 | 1.096 | 1.076 | 1.160 | 1.070 | 1.192 | 1.105 | 1.209 |
| 9 | full | 1.077 | 1.102 | 1.077 | 1.150 | 1.070 | 1.192 | 1.085 | 1.206 |
| 10 | full | 1.078 | 1.106 | 1.078 | 1.157 | 1.076 | 1.195 | 1.097 | 1.207 |
| 11 | full | 1.079 | 1.112 | 1.079 | 1.154 | 1.076 | 1.197 | 1.095 | 1.206 |

## Per layer: value

| Layer | Type | zstd row plain | zstd row byte | zstd column plain | zstd column byte | lzma row plain | lzma row byte | lzma column plain | lzma column byte |
|---|---|---|---|---|---|---|---|---|---|
| 0 | full | 1.077 | 1.105 | 1.077 | 1.124 | 1.079 | 1.233 | 1.106 | 1.225 |
| 1 | full | 1.077 | 1.101 | 1.077 | 1.134 | 1.073 | 1.220 | 1.107 | 1.221 |
| 2 | full | 1.075 | 1.095 | 1.075 | 1.117 | 1.074 | 1.227 | 1.100 | 1.225 |
| 3 | full | 1.077 | 1.089 | 1.077 | 1.112 | 1.073 | 1.223 | 1.087 | 1.222 |
| 4 | full | 1.078 | 1.091 | 1.078 | 1.137 | 1.077 | 1.219 | 1.087 | 1.217 |
| 5 | full | 1.078 | 1.098 | 1.078 | 1.136 | 1.075 | 1.211 | 1.098 | 1.213 |
| 6 | full | 1.080 | 1.116 | 1.080 | 1.146 | 1.077 | 1.205 | 1.100 | 1.206 |
| 7 | full | 1.079 | 1.110 | 1.079 | 1.133 | 1.075 | 1.197 | 1.083 | 1.201 |
| 8 | full | 1.080 | 1.110 | 1.080 | 1.127 | 1.076 | 1.199 | 1.091 | 1.199 |
| 9 | full | 1.079 | 1.085 | 1.079 | 1.126 | 1.075 | 1.197 | 1.096 | 1.199 |
| 10 | full | 1.079 | 1.106 | 1.079 | 1.117 | 1.074 | 1.199 | 1.084 | 1.199 |
| 11 | full | 1.078 | 1.098 | 1.078 | 1.129 | 1.073 | 1.193 | 1.085 | 1.195 |
