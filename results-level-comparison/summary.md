# Default vs maximum compression level

- Default: zstd level 3, xz preset 6 (`results-zstd3-xz6/`)
- Maximum: zstd level 19, xz preset 9 (`results-zstd19-xz9/`)
- Variants: layout (row = per token, column = per channel) x shuffle (plain, byte)
- Ratio = raw / compressed; change = default ratio / maximum ratio - 1
- Interpretation: see [findings.md](findings.md)
- Not in charts: K2-Horizon-7B (1 cached token)

## Zstd key ratio: level 3 / level 19 (change)

| Model | row / plain | row / byte | column / plain | column / byte |
|---|---|---|---|---|
| gemma-4-12B | 1.268 / 1.266 (+0.23%) | 1.296 / 1.408 (-7.93%) | 1.268 / 1.294 (-1.97%) | 1.354 / 1.456 (-7.03%) |
| gemma-4-E4B | 1.273 / 1.272 (+0.10%) | 1.305 / 1.415 (-7.78%) | 1.273 / 1.304 (-2.35%) | 1.363 / 1.465 (-7.00%) |
| gpt-oss-20b | 1.258 / 1.254 (+0.33%) | 1.307 / 1.395 (-6.34%) | 1.253 / 1.277 (-1.89%) | 1.376 / 1.465 (-6.03%) |
| gpt2 | 1.077 / 1.075 (+0.13%) | 1.104 / 1.197 (-7.79%) | 1.077 / 1.075 (+0.12%) | 1.167 / 1.220 (-4.31%) |
| K2-Horizon-7B | 0.986 / 1.012 (-2.54%) | 1.004 / 1.028 (-2.36%) | 0.986 / 1.012 (-2.54%) | 1.004 / 1.028 (-2.36%) |
| Llama-2-7b-hf | 1.074 / 1.073 (+0.14%) | 1.075 / 1.078 (-0.27%) | 1.074 / 1.073 (+0.09%) | 1.076 / 1.103 (-2.48%) |
| Llama-3.1-8B-Instruct | 1.272 / 1.268 (+0.35%) | 1.295 / 1.405 (-7.84%) | 1.268 / 1.295 (-2.06%) | 1.365 / 1.468 (-7.01%) |
| Qwen3.5-9B | 1.269 / 1.266 (+0.31%) | 1.294 / 1.405 (-7.86%) | 1.269 / 1.295 (-2.00%) | 1.379 / 1.472 (-6.35%) |

## Zstd value ratio: level 3 / level 19 (change)

| Model | row / plain | row / byte | column / plain | column / byte |
|---|---|---|---|---|
| gemma-4-12B | 1.289 / 1.286 (+0.21%) | 1.315 / 1.427 (-7.87%) | 1.278 / 1.279 (-0.12%) | 1.329 / 1.430 (-7.06%) |
| gemma-4-E4B | 1.301 / 1.298 (+0.20%) | 1.339 / 1.447 (-7.52%) | 1.287 / 1.304 (-1.33%) | 1.385 / 1.478 (-6.31%) |
| gpt-oss-20b | 1.300 / 1.296 (+0.32%) | 1.345 / 1.430 (-5.97%) | 1.290 / 1.289 (+0.06%) | 1.346 / 1.431 (-5.89%) |
| gpt2 | 1.078 / 1.077 (+0.12%) | 1.100 / 1.203 (-8.54%) | 1.078 / 1.077 (+0.12%) | 1.128 / 1.207 (-6.51%) |
| K2-Horizon-7B | 0.990 / 1.013 (-2.27%) | 1.006 / 1.030 (-2.32%) | 0.990 / 1.013 (-2.27%) | 1.006 / 1.030 (-2.32%) |
| Llama-2-7b-hf | 1.100 / 1.098 (+0.15%) | 1.100 / 1.100 (+0.00%) | 1.090 / 1.091 (-0.04%) | 1.087 / 1.093 (-0.57%) |
| Llama-3.1-8B-Instruct | 1.286 / 1.282 (+0.27%) | 1.307 / 1.419 (-7.88%) | 1.276 / 1.275 (+0.07%) | 1.313 / 1.418 (-7.37%) |
| Qwen3.5-9B | 1.266 / 1.263 (+0.25%) | 1.292 / 1.401 (-7.82%) | 1.266 / 1.278 (-0.91%) | 1.345 / 1.438 (-6.42%) |

## LZMA ratio: preset 6 vs preset 9

Identical for every model, tensor, layout and shuffle. Presets 6-9 only change the dictionary size (8 MiB to 64 MiB) and every per-head file is under 64 KB, so the larger dictionary is never used.

## Compression speed (single thread, MB/s of raw unshuffled data)

| Model | zstd -3 | zstd -19 | xz -6 | xz -9 |
|---|---|---|---|---|
| Llama-2-7b-hf | 847.7 | 20.1 | 4.7 | 1.1 |
| Llama-3.1-8B-Instruct | 823.2 | 12.0 | 4.1 | 2.6 |

![ratio change](ratio_change.png)

![speed](speed.png)
