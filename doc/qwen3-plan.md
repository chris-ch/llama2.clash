# Qwen3-1.7B implementation plan

Run Qwen3-1.7B on an FPGA with 4-bit weights, INT8 activations, an INT8 KV cache and an 8,192-token
context, with thinking mode working. All sizes are in the [size specification](qwen3-sizes.md).

Performance and resource figures in this document are estimates. Nothing has been synthesised yet.

## Target

| Item | Value |
| ---- | ----- |
| Model | [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) |
| Weights | 4-bit, groups of 32, one 8-bit scale per group |
| Activations entering multipliers | INT8, one scale per vector |
| KV cache | INT8, one 16-bit scale per head vector |
| Hidden state between layers | 32-bit fixed point, ±32,768 |
| Compute | One shared engine with 256 multipliers |
| Thinking mode | Required |
| Context | 8,192 tokens, configurable (the model itself allows 40,960) |
| Prototype device | XC7V2000T (Virtex-7), Vivado 2026.1 Basic |
| Assumed memory | One 64-bit DDR3-1600 channel: 12.8 GB/s peak, 10.24 GB/s at 80% efficiency |
| Assumed clock | 200 MHz; at least 160 MHz is needed to keep up with the memory |

### Model shape

| Parameter | Value | Parameter | Value |
| --------- | ----- | --------- | ----- |
| `ModelDimension` | 2048 | `HeadDimension` | 128 |
| `HiddenDimension` | 6144 | `VocabularySize` | 151,936 |
| `NumLayers` | 28 | `SequenceLength` | 8192 |
| `NumQueryHeads` | 16 | RoPE base | 1,000,000 |
| `NumKeyValueHeads` | 8 | RMSNorm epsilon | 1e-6 |

Input and output embeddings are shared. There are no bias terms.

### Size and speed summary

| Item | Value |
| ---- | ----- |
| Weights, including scales | 914 MB |
| KV cache at 8,192 tokens, including scales | 477 MB |
| Total DRAM | 1.39 GB |
| Generation, empty context | 10.9 tokens/s |
| Generation, full context | 7.2 tokens/s |
| Generating 4,000 thinking tokens | 7 min |
| Wait after a 1,000-token prompt | 77 s |
| Wait after a 4,000-token prompt | 5.7 min |

The engine is twice as wide as one token needs when reading weights. Using the other half to process
two prompt tokens at once would cut the prompt times almost by half (40 s and 3.3 min). This is
optional in the first version.

## What must change

### Already supported

Grouped KV heads (two query heads per KV head, as Qwen3 needs), SiLU-gated FFN, RMSNorm, shared
embeddings, and weights streamed from DRAM. The RoPE base only affects the cos/sin tables, which are
loaded from DRAM.

### Compute

- **Too many multipliers.** Every Q, K and V head has its own 64-lane `parallel64RowProcessor`, and
  the output projection has another. For Qwen3 that is 33 engines, 2,112 lanes and about 4,200 DSPs,
  against 2,160 on the device. All of them wait on the same weights port.
- **Slow FFN.** `FFNProjector` uses 4 lanes. The Qwen3 FFN would take 264 million cycles per token,
  or 1.3 s at 200 MHz.
- **Slow attention.** `KVCacheBankController` handles one element per cycle, about 300 cycles per
  cached position. At 8,192 positions that is roughly 0.34 s per token.
- **Activations in registers.** `rcColumn` is a full `Vec ModelDimension FixedPoint`: 65,536 bits per
  copy for Qwen3. This already causes Vivado to run out of memory (see [TODO.md](../TODO.md)).

One shared engine with 256 multipliers, fed from on-chip memory, replaces all of these. A 64-byte beat
carries either 128 weights, or 64 cached K values that are each used by two query heads. The weighted
sum of V uses a separate 128-multiplier unit, because it keeps a running sum per element.

### Numeric range

In the current RTL, `FixedPoint` is `SFixed 12 20`, with a range of ±2048, and its arithmetic saturates.
The sums in `RmsNormSeq`, `AttentionHead` and `parallel64RowProcessor` use that same type and are too
narrow for Qwen3. For example, the norm saturates once the mean square of 2,048 elements reaches 1.

The target architecture avoids this in three ways:

- Values are INT8 at the multipliers, and sums are integers wide enough for the worst case
  ([accumulator widths](qwen3-sizes.md#3-accumulator-widths)).
- The hidden state uses `SFixed 16 16`, for a range of ±32,768.
- The RMSNorm sum of squares is 64 bits wide, and its inverse square root is kept as a mantissa and
  an exponent.

### Data formats

- **4-bit weights.** `RowI8E` has one power-of-two exponent per row, which is likely too coarse for
  4 bits. Proposed layout for a 2,048-column row: 16 beats of weights plus 1 beat of 64 group scales.
  A 6,144-column row takes 48 + 3 beats.
- **Output matrix (WO).** It is stored per head, as 128-column rows. Merging the heads into
  2,048-column rows avoids wasting space on alignment.
- **INT8 activations.** Each vector is computed at 32 bits, then quantised once its largest value is
  known.
- **INT8 KV cache.** Each head vector takes exactly 2 beats. Scales are kept in a separate region so
  that vectors stay aligned.
- **Bursts.** AXI bursts must not cross a 4 KiB boundary, so the limit is 64 beats, not 256. Matrices
  are read as consecutive 4 KiB bursts.

### Model

- **QK-Norm.** New RMSNorm of size 128 on every query and key vector, after projection and before RoPE.
- **RoPE ordering.** The RTL rotates adjacent pairs (0,1), (2,3)…. Hugging Face weights pair element
  `i` with `i + 64`. The converter must reorder the Q and K rows and the QK-Norm weights to match.
- **Host software.** New safetensors converter, byte-level BPE tokenizer, chat template and stop tokens.

## Phases

Phases run in order, except that the converter and tokenizer (4a) can start once the number formats
are fixed at the end of phase 1.

### Phase 1: quantized model in Python

Decides whether the number formats work, before any RTL is written. We quantise the original model
ourselves rather than start from a published 4-bit checkpoint:

- The [MLX AWQ](https://huggingface.co/mlx-community/Qwen3-1.7B-4bit-AWQ) checkpoint adds an offset to
  every weight group, and defines no activation or KV cache format. It remains useful for comparison.
- [EdgeRazor](https://huggingface.co/zhangsq-nju/Qwen3-1.7B-EdgeRazor-4bit) has nearly the right formats,
  but was trained without thinking mode. Its INT8 rules are our starting point: one activation scale per
  256 elements, one KV scale per 128-element head vector.

The code is in [`python/`](../python/).

1a. Baseline

- [ ] Run the original model; record reference logits, perplexity and thinking-mode accuracy

1b. Weights

- [ ] Quantise to signed 4 bits without offsets, in groups of 32, 64, 128 and 256
- [ ] Compare plain rounding with a calibrated method (GPTQ or AWQ), calibrated on the model's own
      thinking output
- [ ] Compare candidate encodings for the group scale

1c. Activations and KV cache

- [ ] Model the INT8 KV cache
- [ ] Model INT8 activations with one scale per vector, per 256 and per 32 elements; if still too coarse,
      16-bit activations

1d. Exact integer model

- [ ] Record the range of every intermediate value, up to 8,192 tokens, and confirm the ranges of the
      hidden state, SiLU output and logits
- [ ] Model the integer arithmetic exactly, including rounding, saturation and lookup tables
- [ ] Write the chosen formats to `doc/qwen3-numerics.md`, update the size specification, and export
      reference vectors for the RTL tests

**Done when**, compared with the original model:

- perplexity is within 5%,
- accuracy on the thinking-mode problems shows no clear drop,
- it does not loop or run out of tokens noticeably more often,
- and no accumulator saturates on the test text.

These limits are proposals. Perplexity alone is not enough, because small errors can build up over a long
chain of reasoning. If the limits are missed, consider 5- or 6-bit weights, or training with quantisation.

### Phase 2: shared engine, on the existing Llama models

Keeps the existing tests as the reference while the architecture changes.

- [ ] Size every accumulator from its inputs and term count, and add worst-case tests
- [ ] Build the engine with 256 multipliers; weight width, activation width and batch size are parameters
- [ ] Quantise activations to INT8 at the engine input
- [ ] Move the FFN, Q/K/V, WO and output projection onto it, one at a time
- [ ] Move the Q·K product onto it and build the separate V accumulation unit
- [ ] Compute attention in two passes per KV head: all K, then all V
- [ ] Merge the KV and weight memory ports into one, with bursts of at most 64 beats
- [ ] Remove the per-head engines and the `Vec` activation registers
- [ ] Synthesise for the XC7V2000T and record area and timing

**Done when** `make test` passes, the 260K model matches a Python model using the same INT8 activations,
its generated text stays sensible, and synthesis finishes with one engine at 160 MHz or more. The
current 260K reference values assume 32-bit activations, so they must be regenerated.

### Phase 3: 4-bit weights and INT8 KV cache

- [ ] Add the 4-bit row format, its DRAM layout and its parser
- [ ] Apply group scales inside the engine
- [ ] Quantise K and V on write; apply the scales on read
- [ ] Extend the layout round-trip tests to both formats

**Done when** the RTL matches the Python model exactly on a nano-sized model using both formats.

### Phase 4: Qwen3

4a. Host software

- [ ] Converter from safetensors to the DRAM image, including the RoPE reordering
- [ ] Tokenizer, checked against the Hugging Face tokenizer on a mixed-language sample
- [ ] Chat template, stop tokens, and a clean stop at 8,192 tokens

4b. Hardware

- [ ] Add `model-qwen3-nano` ([dimensions](qwen3-sizes.md#10-test-configuration)) and
      `model-qwen3-1b7` configurations
- [ ] Add QK-Norm
- [ ] Skip the output projection for all prompt tokens except the last
- [ ] Check the sampler with the larger vocabulary

**Done when** `model-qwen3-nano` matches the Python model exactly, and the Python model running the
converted 1.7B image generates the same text as the phase 1 model.

A full 1.7B token takes over 14 million cycles, too slow for routine Clash simulation. Full-size RTL
checks should use single layers, or Verilator on the generated Verilog.

### Phase 5: full synthesis

- [ ] Generate Verilog for `model-qwen3-1b7`
- [ ] Add the DDR3 controller, clock crossing and host link
- [ ] Place and route for the XC7V2000T; watch paths that cross between its four dies

**Done when** timing closes at 160 MHz or more with the memory controller included.

### Phase 6: board

- [ ] Load the weights and run the memory test
- [ ] Compare generated tokens with the Python model
- [ ] Measure speed at 0, 2,048 and 4,000 tokens of context

**Done when** the output matches and speed is within 20% of the [estimates](qwen3-sizes.md#8-work-and-time-per-token), or the gap is explained.

## Open decisions

| Decision | Needed by | Default |
| -------- | --------- | ------- |
| Process two prompt tokens at once? | Start of phase 2 | No, but keep it possible |
| Weight group size | End of phase 1 | 32 |
| Activation format | End of phase 1 | INT8, one scale per vector |
| Acceptable quality loss | Before judging 1b | Limits listed in phase 1 |
| Which XC7V2000T board, and its memory | Start of phase 5 | One 64-bit DDR3-1600 channel |
| Host link | Start of phase 5 | PCIe |

## Branch rules

- Work happens on `qwen3-1.7b`. The Llama 2 configurations keep working until phase 4 is done, because
  their tests are the reference for phases 2 and 3.
- Renaming the `LLaMa2.*` modules waits until after phase 4, to keep diffs readable.
