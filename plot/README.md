# KIVI-style 3D plots of |K| and |V| (`out-*.png`)

Each `out-<model>.png` shows the magnitude of one attention head's cached keys and values as 3D surfaces, in the style of [KIVI](https://github.com/jy-yuan/KIVI/blob/main/vis/vis.ipynb). The plots come from the "KIVI-style 3D visualization" cells in `../kvc.ipynb`. Each image is cropped from the matching `<model>/kvc_h0.png`, which has 8 layers per row; the crop keeps 4 of them. The crop also cuts off the figure title, so only part of it is visible in the top corner.

## How to read a plot

- **Top row: |K|** (absolute value of the keys). **Bottom row: |V|** (absolute value of the values).
- **Columns:** 4 layers, all for **head 0**. Each panel's title gives the layer number.
- **Token axis:** position in the cached sequence (about 125 tokens: the prompt "What is KV cache?" plus 120 generated tokens).
- **Channel axis:** dimension within the head (`head_dim`: 64, 128, 256 or 512 depending on the model).
- **Height and colour:** magnitude. Blue is small and red is large. Colour is scaled separately in each panel, so compare heights using the z-axis numbers, not the colours.

What to look for:

- **A ridge running along the token axis** means a few *channels* are large for every token. These are outlier channels. A per-token quantization block contains those channels, so their large values set a big scale for the whole block and the other channels lose precision. Quantizing **per channel** gives each channel its own scale and avoids this.
- **Isolated spikes scattered over tokens and channels**, with no fixed ridge, mean there are no fixed outlier channels. Per-token quantization then works well.

KIVI's observation is that keys look like the first case and values like the second. That is why it quantizes keys per channel and values per token.

## Layers shown

| Image | Layers (head 0) | Channels | Notes |
|---|---|---|---|
| `out-gpt2.png` | 0, 1, 2, 3 | 64 | fp32; first 4 of 12 layers |
| `out-Llama-2-7b-hf.png` | 3, 7, 11, 15 | 128 | fp16 |
| `out-Llama-3.1-8B-Instruct.png` | 3, 7, 11, 15 | 128 | |
| `out-Qwen3.5-9B.png` | 19, 23, 27, 31 | 256 | last 4 of the 8 full-attention layers (the others are linear attention, with no KV cache) |
| `out-gemma-4-12B.png` | 4, 10, 16, 22 | 256 | sliding-window layers |
| `out-gemma-4-E4B.png` | 2, 5, 8, 11 | 256 (layers 2, 8), 512 (layers 5, 11) | layers 5 and 11 are full-attention layers with a wider head |
| `out-gpt-oss-20b.png` | 2, 5, 8, 11 | 64 | 124 tokens |

K2-Horizon-7B has no `out-` image: its cache holds only 1 token, so there is no token axis to plot.

## Plots

### gpt2

![gpt2: |K| and |V| for head 0, layers 0, 1, 2, 3](out-gpt2.png)

### Llama-2-7b-hf

![Llama-2-7b-hf: |K| and |V| for head 0, layers 3, 7, 11, 15](out-Llama-2-7b-hf.png)

### Llama-3.1-8B-Instruct

![Llama-3.1-8B-Instruct: |K| and |V| for head 0, layers 3, 7, 11, 15](out-Llama-3.1-8B-Instruct.png)

### Qwen3.5-9B

![Qwen3.5-9B: |K| and |V| for head 0, layers 19, 23, 27, 31](out-Qwen3.5-9B.png)

### gemma-4-12B

![gemma-4-12B: |K| and |V| for head 0, layers 4, 10, 16, 22](out-gemma-4-12B.png)

### gemma-4-E4B

![gemma-4-E4B: |K| and |V| for head 0, layers 2, 5, 8, 11](out-gemma-4-E4B.png)

### gpt-oss-20b

![gpt-oss-20b: |K| and |V| for head 0, layers 2, 5, 8, 11](out-gpt-oss-20b.png)

## What the plots show

These are observations from one head and one short prompt per model, so treat them as examples, not general rules.

### Keys have outlier channels

- **Llama-2 and Llama-3.1:** the clearest case. In layers 7 and 15, a block of channels in the upper half of the head reaches 8–12 for nearly every token, while the rest stay below about 2. Layer 11 of Llama-2 shows the same thing as a row of thin spikes at a few fixed channels.
- **gpt-oss-20b:** the most extreme. In layers 5 and 11, a band of channels reaches 30–60 across all tokens, while the other channels are close to 0.
- **gpt2:** has large regions rather than sharp bands. In layer 1, for example, the upper channels are larger for most tokens.
- **gemma-4 (12B and E4B):** key magnitudes are small (at most about 1.3 for 12B and 0.6 for E4B), much smaller than in the other models. There is still some channel structure, such as the raised upper channels in 12B layer 4. The values are larger (up to about 16).
- **Qwen3.5:** keys are less banded than in the Llama models. The large values are spread over many channels, with a raised region at certain channels in layer 19.

### Values are mostly spread out, with exceptions

- **Llama, gpt-oss and gpt2:** values have no fixed outlier channels. Large entries appear as scattered spikes at different tokens and channels. Values are also much smaller than keys: in Llama, values stay below about 2.5 while keys reach 10–14.
- **Qwen3.5 is the main exception.** Its values are large (up to about 25–45). Layer 31 shows ridges along the token axis, so some value channels are outliers too. In layer 19, nearly all of the value magnitude is one spike of about 45 at the first token.
- **gemma-4-12B:** in layers 4 and 10, the values have a row of thin spikes along the token axis at one channel near the top of the head. This is an outlier channel in the values, not the keys.
- **gemma-4-E4B layer 11:** the upper half of the value channels is larger for all tokens.

### First-token spikes

Several panels have a single tall spike at token 0: Qwen3.5 layer 19 values, gemma-4-12B layer 22 keys and gpt-oss layer 2 keys. The first token often gets unusual keys and values because many heads use it as an "attention sink", a default position to attend to.

## How this relates to the results

- **Quantization:** outlier key channels explain why per-channel Q8_0 is 1.2–3.2x more accurate than per-token Q8_0 for keys (see `../results-quant/findings.md`). They also back the main README's recommendation to quantize keys per channel and values per token. The Qwen3.5 and gemma-4 value outliers suggest that values can benefit from per-channel scales too, in some models.
- **Lossless compression:** when one channel keeps a similar magnitude across tokens, its exponent bytes repeat. Storing keys per channel, especially after byte shuffle, places those similar bytes next to each other. This fits the README's finding that keys compress 1–7% better per channel.
