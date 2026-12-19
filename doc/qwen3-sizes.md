# Qwen3-1.7B size specification

Sizes for the target architecture described in the [implementation plan](qwen3-plan.md).

How to read the figures:

- **Exact**: follows from the model shape and the chosen formats (sections 1 to 6).
- **Estimate**: performance and FPGA resources (sections 7 to 9). Nothing has been synthesised yet.
- Units: 1 KiB = 1,024 bytes; MB and GB are decimal. A *beat* is one 64-byte transfer.

## 1. Model

| Parameter | Value | Index width |
| --------- | ----- | ----------- |
| Layers | 28 | 5 bits |
| Model dimension | 2,048 | 11 bits |
| FFN hidden dimension | 6,144 | 13 bits |
| Query heads | 16 | 4 bits |
| KV heads | 8 | 3 bits |
| Head dimension | 128 | 7 bits |
| Vocabulary | 151,936 | 18 bits |
| Context length | 8,192 | 13 bits |
| Query heads per KV head | 2 | 1 bit |
| Rotary pairs per head | 64 | 6 bits |

### Parameters

| Matrix | Rows × columns | Copies | Parameters |
| ------ | -------------- | ------ | ---------- |
| Embedding / output | 151,936 × 2,048 | 1 | 311,164,928 |
| Q | 2,048 × 2,048 | 28 | 117,440,512 |
| K | 1,024 × 2,048 | 28 | 58,720,256 |
| V | 1,024 × 2,048 | 28 | 58,720,256 |
| WO | 2,048 × 2,048 | 28 | 117,440,512 |
| W1 (gate) | 6,144 × 2,048 | 28 | 352,321,536 |
| W2 (down) | 2,048 × 6,144 | 28 | 352,321,536 |
| W3 (up) | 6,144 × 2,048 | 28 | 352,321,536 |
| Norm weights | 2 × 2,048 + 2 × 128 per layer, + 2,048 | | 123,904 |
| **Total** | | | **1,720,574,976** |

Input and output embeddings share one matrix.

## 2. Number formats

| Value | Format | Bits |
| ----- | ------ | ---- |
| Weight | Signed integer, -8 to 7 | 4 |
| Weight group scale (32 weights) | Unsigned integer | 8 |
| Weight matrix exponent (197 matrices) | Signed power of two | 8 |
| Activation entering the engine | Signed integer, -127 to 127 | 8 |
| Activation scale, one per vector | 16-bit mantissa + 8-bit exponent | 24 |
| K and V cache element | Signed integer, -127 to 127 | 8 |
| K and V scale, one per 128-element vector | Encoding set in phase 1 | 16 |
| Hidden state (residual) | `SFixed 16 16`, ±32,768 | 32 |
| Projection results before quantisation | `SFixed 16 16` | 32 |
| SiLU(gate) | `SFixed 8 8` (range to confirm in phase 1) | 16 |
| Norm weight | `SFixed 12 20` | 32 |
| Rotary cos / sin | `SFixed 2 14` | 16 |
| Attention score | `SFixed 16 16` | 32 |
| Softmax exponential | `UFixed 1 15`, 0 to 1 | 16 |
| Logit stored for sampling | `SFixed 8 8` (range to confirm in phase 1) | 16 |
| Token identifier | Unsigned | 18 |

Fallbacks if one scale per activation vector is too coarse: one scale per 32 activations
(64 scales for 2,048 elements, 192 for 6,144), or 16-bit activations.

## 3. Accumulator widths

Widths are for the worst possible input, so none of these sums can overflow.

| Sum | Largest magnitude | Width |
| --- | ----------------- | ----- |
| One weight group: 32 × (INT4 × INT8) | 32,512 | 16 bits signed |
| Group sum × 8-bit scale | 8,290,560 | 24 bits signed |
| Full row, 2,048 columns (64 groups) | 530,595,840 | 30 bits signed |
| Full row, 6,144 columns (192 groups) | 1,591,787,520 | 32 bits signed |
| Q·K, 128 × (INT8 × INT8) | 2,064,512 | 22 bits signed |
| Softmax denominator, 8,192 terms | 268,435,456 | 29 bits unsigned |
| Weighted V, 8,192 × (16-bit × INT8) | 68,181,565,440 | 37 bits signed |
| RMSNorm sum of squares, 2,048 elements | 2^41 | 64 bits (`UFixed 42 22`) |
| RMSNorm sum of squares, 128 elements (QK-Norm) | 2^37 | Same 64-bit unit |
| Sampler sum of exponentials, 151,936 terms | 4,978,638,848 | 33 bits unsigned |

The row accumulator is built 32 bits wide, and the V accumulator 48 bits wide to match a DSP slice.
Conversions back to a stored format round and saturate, and raise a flag in simulation if they saturate.

## 4. Weight layout

Each row starts with its group scales, followed by its weights. Every beat holds 64 scales or 128 weights.

| Row length | Scale beats | Weight beats | Total | Bytes |
| ---------- | ----------- | ------------ | ----- | ----- |
| 2,048 | 1 | 16 | 17 | 1,088 |
| 6,144 | 3 | 48 | 51 | 3,264 |

| Matrix | Beats per copy | Bytes per copy | Bytes, all layers |
| ------ | -------------- | -------------- | ----------------- |
| Embedding / output | 2,582,912 | 165,306,368 | 165,306,368 |
| Q | 34,816 | 2,228,224 | 62,390,272 |
| K | 17,408 | 1,114,112 | 31,195,136 |
| V | 17,408 | 1,114,112 | 31,195,136 |
| WO | 34,816 | 2,228,224 | 62,390,272 |
| W1 (gate) | 104,448 | 6,684,672 | 187,170,816 |
| W2 (down) | 104,448 | 6,684,672 | 187,170,816 |
| W3 (up) | 104,448 | 6,684,672 | 187,170,816 |
| **Total** | | | **913,989,632** |

Group scales add 6.25% to the weights. WO is stored as full 2,048-column rows, not per head.

## 5. DRAM map

One address space, byte addresses, every region aligned to 4 KiB.

| Region | Start | Size (bytes) |
| ------ | ----- | ------------ |
| Header (matrix exponents, configuration) | `0x00000000` | 4,096 |
| Embedding / output | `0x00001000` | 165,306,368 |
| Final norm | `0x09DA7000` | 8,192 |
| Rotary cos and sin | `0x09DA9000` | 2,097,152 |
| Layers 0 to 27 | `0x09FA9000` | 749,256,704 |
| K cache | `0x36A35000` | 234,881,024 |
| V cache | `0x44A35000` | 234,881,024 |
| K scales | `0x52A35000` | 3,670,016 |
| V scales | `0x52DB5000` | 3,670,016 |
| **End** | `0x53135000` | **1,393,774,592** |

- Total: 1.39 GB (1.30 GiB), so addresses need 31 bits and 2 GB of DRAM is enough.
- Image loaded at start-up (everything before the KV cache): 916,672,512 bytes (917 MB).

### Inside one layer

| Region | Offset in layer | Size (bytes) |
| ------ | --------------- | ------------ |
| Attention norm | `0x0000000` | 8,192 |
| Q | `0x0002000` | 2,228,224 |
| K | `0x0222000` | 1,114,112 |
| V | `0x0332000` | 1,114,112 |
| Q-norm and K-norm (512 bytes each, padded) | `0x0442000` | 4,096 |
| WO | `0x0443000` | 2,228,224 |
| FFN norm | `0x0663000` | 8,192 |
| W1 (gate) | `0x0665000` | 6,684,672 |
| W2 (down) | `0x0CC5000` | 6,684,672 |
| W3 (up) | `0x1325000` | 6,684,672 |
| **Layer stride** | | **26,759,168** |

### KV cache

Order: `[layer][KV head][position][element]`.

| Item | Size |
| ---- | ---- |
| One K or V vector | 128 bytes, 2 beats |
| K for one layer and head, full context | 1 MiB, 16,384 beats |
| K scales for one layer and head, full context | 16 KiB, 256 beats |
| K and V added per token | 57,344 bytes |
| Scales added per token | 896 bytes |
| K and V, full context | 469,762,048 bytes (448 MiB) |
| Scales, full context | 7,340,032 bytes (7 MiB) |

| Context length | K, V and scales |
| -------------- | --------------- |
| 512 | 28.4 MiB |
| 1,024 | 56.9 MiB |
| 2,048 | 113.8 MiB |
| 4,096 | 227.5 MiB |
| 8,192 | 455.0 MiB |

### AXI

| Item | Value |
| ---- | ----- |
| Memory ports | 1, shared by weights and KV cache |
| Data width | 512 bits |
| Address width | 32 bits (31 used) |
| Longest burst | **64 beats (4 KiB)** |
| Bursts to read all weights once | 223,142 |

AXI does not allow a burst to cross a 4 KiB boundary, which at 64 bytes per beat means 64 beats, not
256. Matrices are contiguous and aligned, so they are read as consecutive 4 KiB bursts regardless of
where rows start.

## 6. On-chip buffers

| Buffer | Elements × bits | Total bits |
| ------ | --------------- | ---------- |
| Hidden state | 2,048 × 32 | 65,536 |
| Wide results waiting for quantisation | 6,144 × 32 | 196,608 |
| SiLU(gate) | 6,144 × 16 | 98,304 |
| Engine input (read 128 elements per cycle) | 6,144 × 8 | 49,152 |
| Q vectors, all heads (read 128 elements per cycle) | 2,048 × 8 | 16,384 |
| Attention scores, 2 query heads | 2 × 8,192 × 32 | 524,288 |
| Weighted V accumulators, 2 query heads | 2 × 128 × 48 | 12,288 |
| Group scales for one row | 192 × 8 | 1,536 |
| Rotary cos and sin, current position | 128 × 16 | 2,048 |
| Logits for sampling | 151,936 × 16 | 2,430,976 |
| Read FIFO | 512 × 512 | 262,144 |
| Write FIFO | 512 × 512 | 262,144 |
| Matrix exponents | 197 × 8 | 1,576 |
| **Total** | | **3,922,984** (3.9 Mb) |

The logits buffer is 62% of the total. Greedy decoding does not need it.

## 7. Compute units

| Unit | Size | Work per cycle |
| ---- | ---- | -------------- |
| Shared engine | 256 multipliers, 5 × 8 bits signed | See below |
| Group adder trees | 8 trees of 32 inputs | 8 group sums |
| Group scale multipliers | 8 of 16 × 8 bits | 8 |
| V accumulation unit | 128 multipliers, 16 × 8 bits | 64 elements for 2 query heads |
| Vector unit (norms, SiLU, rotary, quantisation) | 4 lanes, 32 bits | 4 elements |
| Softmax exponential | 2 units | 1 score per query head every 2 cycles |

The multipliers are 5 bits wide on one side so that a pair can form an 8 × 8 product from a signed high
half and an unsigned low half.

| Engine mode | Operands per beat | Multipliers used |
| ----------- | ----------------- | ---------------- |
| Weights, one token | 128 INT4 weights × INT8 | 128 of 256 |
| Weights, two prompt tokens (optional) | 128 INT4 weights × 2 INT8 vectors | 256 of 256 |
| Q·K | 64 INT8 K elements × 2 query heads | 256 of 256 |

The weighted sum of V needs a separate unit because it keeps 128 running sums per query head instead of
adding everything into one.

### Attention order

For each KV head: read all K vectors and store the scores, then read all V vectors while computing
the exponentials. The largest score is known before the V pass, so nothing has to be rescaled, and both
passes are long sequential reads.

## 8. Work and time per token

Estimates for one 64-bit DDR3-1600 channel at 80% efficiency (10.24 GB/s) and a 200 MHz clock.

| Work | Amount |
| ---- | ------ |
| Weight multiplications | 1,720,451,072 |
| Q·K multiplications at 8,192 positions | 469,762,048 |
| Weighted V multiplications at 8,192 positions | 469,762,048 |
| Weight beats | 14,281,088 |
| K and V beats at 8,192 positions | 7,340,032 |
| K and V scale beats at 8,192 positions | 114,688 |
| Norm, rotary and embedding lookup beats | 7,765 |

| Step | Time |
| ---- | ---- |
| Read layer weights | 73.1 ms |
| Read output projection | 16.1 ms |
| Read KV cache at 8,192 positions | 46.6 ms |
| Vector unit, not overlapped (209,408 cycles) | 1.0 ms |
| Sampling, two passes (303,872 cycles) | 1.5 ms |

| Tokens in context | Time per token | Tokens/s |
| ----------------- | -------------- | -------- |
| 0 | 92 ms | 10.9 |
| 1,024 | 98 ms | 10.2 |
| 2,048 | 104 ms | 9.7 |
| 4,096 | 115 ms | 8.7 |
| 8,192 | 138 ms | 7.2 |

### Prompt processing

The output projection and sampling are skipped for all prompt tokens except the last.

| Prompt length | One token at a time | Two at a time (optional) |
| ------------- | ------------------- | ------------------------ |
| 100 | 7 s | 4 s |
| 1,000 | 77 s | 40 s |
| 4,000 | 5.7 min | 3.3 min |
| 8,000 | 12.9 min | 8.0 min |

### Thinking mode

Thinking tokens cost the same as any others. Starting from a 200-token prompt, generating 4,000 tokens
takes about 7 minutes.

### Clock

| Requirement | Minimum clock |
| ----------- | ------------- |
| Keep up with 10.24 GB/s (80% efficiency) | 160 MHz |
| Keep up with 12.8 GB/s (peak) | 200 MHz |

### Other memory systems

Upper limits with an empty context, at 80% efficiency, if the port width and engine are scaled to match.

| Memory | Peak | Tokens/s |
| ------ | ---- | -------- |
| One 64-bit DDR3-1600 | 12.8 GB/s | 11 |
| Two 64-bit DDR3-1600 | 25.6 GB/s | 21 |
| One 64-bit DDR4-2400 | 19.2 GB/s | 16 |

## 9. FPGA resources

Rough estimates for the XC7V2000T, excluding the memory controller, host link and AXI interconnect.
Phase 2 replaces them with synthesis results.

| Block | LUTs | DSPs | BRAM36 |
| ----- | ---- | ---- | ------ |
| Shared engine (multipliers in LUTs) | 18,000 | 10 | 0 |
| V accumulation unit | 4,000 | 128 | 0 |
| Vector unit and norms | 12,000 | 60 | 4 |
| Softmax and sampler | 5,000 | 20 | 2 |
| Wide vector buffers (LUT RAM) | 4,000 | 0 | 0 |
| Hidden state, wide results, SiLU buffers | 500 | 0 | 14 |
| Attention scores | 200 | 0 | 16 |
| Logits | 300 | 0 | 75 |
| FIFOs, address generation, control | 15,000 | 0 | 16 |
| **Total** | **59,000** | **218** | **127** |
| Available | 1,221,600 | 2,160 | 1,292 |
| Share | 5% | 10% | 10% |

At this size the design should fit in one of the device's four dies, which avoids timing problems on
paths between them.

## 10. Test configuration

`model-qwen3-nano` uses the same formats with small dimensions, for exact comparison with the Python model.

| Parameter | Value | Parameter | Value |
| --------- | ----- | --------- | ----- |
| Layers | 2 | Head dimension | 32 |
| Model dimension | 128 | Vocabulary | 512 |
| FFN hidden dimension | 384 | Context length | 64 |
| Query heads | 4 | KV heads | 2 |

Its rows take 2 beats (128 columns) or 4 beats (384 columns), with the scale beat partly filled. Its
32-byte K and V vectors are padded to one beat.
