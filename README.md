## llama2.clash

__WORK IN PROGRESS__

> **Branch `qwen3-1.7b`:** this branch adapts the design to run **Qwen3-1.7B** with 4-bit weights,
> INT8 activations and KV cache, and an 8K context. The RTL still implements Llama 2 for now. See the
> [implementation plan](doc/qwen3-plan.md) and [size specification](doc/qwen3-sizes.md).

<p align="center">
  <a href="https://github.com/QwenLM/Qwen3"><img src="assets/logo_qwen3.png" width="400" alt="Qwen3 logo"></a>
</p>

<p align="center">
  <sub>The Qwen3 logo belongs to the Qwen team and is used only to identify the model.
  This project is not affiliated with or endorsed by the Qwen team.</sub>
</p>

A **Haskell/Clash** implementation of the **Llama 2** decoder, inspired by Andrej Karpathy’s minimalist pure C reference [llama2.c](https://github.com/karpathy/llama2.c).

This repository started after I first ported `llama2.c` to plain Haskell in [llama2.hs](https://github.com/chris-ch/llama2.hs). That migration naturally led to the next question:

> *What would it look like to push the same architecture all the way into hardware description with Clash?*

`llama2.clash` is the result: an experiment in expressing a transformer decoder in idiomatic Haskell while keeping it synthesizable to Verilog via [Clash](https://clash-lang.org/).

Although the project is exploratory, it also has practical value as a **hardware/software co-design reference** for transformer inference. It provides a concrete way to study:

- how decoder components map to hardware,
- how DRAM bandwidth and on-chip memory affect performance,
- where latency bottlenecks appear as model sizes scale,
- and how a high-level typed description can still produce synthesizable RTL.

In that sense, this repository is best viewed as a **reference implementation for transformer hardware exploration**: useful for FPGA/ASIC architecture experiments, reproducible numeric validation, and as a starting point for custom inference accelerators.

At the moment, the repository supports:

- **software simulation** of several model sizes,
- **numeric validation** against Python/reference behavior,
- and **Verilog generation** for Clash-synthesizable top entities.

Notably, full Verilog generation is no longer limited to toy-scale models: in practice, even very large configurations are now tractable with Clash. On a regular laptop, I have successfully generated Verilog for:

- **Llama 2 13B** in **under 30 minutes**
- **Llama 2 70B** in **about 1 hour**

This makes the repository useful not just as a conceptual exercise, but as a realistic frontend for large-model hardware architecture experiments.

## Running openllm

The Haskell project lives in [`haskell/`](haskell/); model files remain in the
repository-root `data/` directory. VS Code's **haskell build**, **haskell test**,
and **haskell container shell** tasks run Cabal in the Docker image defined by
`.devcontainer/Dockerfile`, mounting the repository at `/workspace`. The shell
task is useful for running commands such as `cabal run`; host-side Vivado scripts
stay in `tools/`. Clash writes RTL to the shared repository-root `temp/`
directory for Vivado to consume.

From a terminal on the host, use the top-level `Makefile`; nothing but Docker and
`make` is needed outside the container:

```shell
make image        # build the container image (first time, or after Dockerfile changes)
make build
make run MODEL=model-15m ARGS='--temperature 0.8 --seed 123 "In that little town"'
make test         # or test-full
make synth MODEL=model-nano MODE=hierarchical
make shell
```

For anything else, `tools/container.sh <command>` runs a command in `haskell/`
inside the container. The bare `cabal` commands below can be run this way.
VS Code's Haskell extension also uses the container, through `tools/hls.sh`.

You will need to download one of the pretrained model checkpoints, for example the TinyStories models from [Hugging Face](https://huggingface.co/karpathy/tinyllamas/tree/main):

```shell
wget --directory-prefix=../data https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin
```

Larger checkpoints are also available for better output quality:

```shell
wget --directory-prefix=../data https://huggingface.co/karpathy/tinyllamas/resolve/main/stories110M.bin
```

Once a model is downloaded, you can run `openllm` immediately:

```shell
cabal run openllm --flag model-15m -- --temperature 0.8 --seed 123 "In that little town"
```

Example output (here using the 110M model):

```text
<s>
In that little town, there was a humble house. In the house lived a kind man named Tom. Tom had a big potato farm. He loved to grow potatoes and share them with his friends.
One day, a little girl named Lily came to Tom's house. She was hungry and asked, "Can I have a potato, please?" Tom smiled and said, "Of course, Lily! I have many potatoes to offer you."
Tom gave Lily a big potato from his farm. Lily was very happy and said, "Thank you, Tom!" She went back to her home and ate the potato. It was the best potato she had ever tasted.
The next day, Lily came back to Tom's house with a big smile. She had a big bag of coins. "Tom, I want to give you this coins to say thank you for the potato," she said. Tom was very happy and thanked Lily for the coins.
From that day on, Lily and Tom became good friends. They would often talk and share potatoes from the humble little house. And they all lived happily ever after.
<s>
```

## Reproducible output

```shell
cabal run openllm --flag model-15m -- --temperature 0 --seed 123 "Hi"
```

```text
 Hippy was a very happy dog. He loved to play in the park with his friends. One day, he was playing with a ball and he was running around with his friends. Suddenly, he saw a big, scary dog. He was so scared that he started to bark and growl.
Hippy's friends were scared too and they ran away. [...]"
```

For debugging / testing with the 260K model:

```shell
cabal run openllm --flag model-260k -- --temperature 0 --seed 123 "Hi"
```

```text
<s>
 Hibo and Anna, Anna, Anna, came to visit her. She saw a big box and asked Anna. [...]
```

## Testing

The test suite supports two model configurations:

| Command          | Model             | Time    | When to use                    |
| ---------------- | ----------------- | ------- | ------------------------------ |
| `make test`      | nano (ModelDim=8) | ~2-3 min   | Day-to-day development         |
| `make test-full` | 260K              | ~10 min | Pre-merge / numeric validation |

```shell
# Fast tests (nano model — all unit + integration tests)
make test

# Full numeric validation (260K model — checks exact layer norms vs Python reference)
make test-full
```

The nano model has tiny dimensions (`ModelDimension=8`, `HeadDimension=2`, 2 layers), so every DRAM fetch is a single beat and simulation finishes quickly.

To run a single test by name:

```shell
make test ARGS='--test-options="--match \"Layer 0 output norm\""'
# or directly:
cabal test openllm-test -f model-nano -f -model-260k \
  --test-show-details=direct \
  --test-options='--match "Layer 0 output norm"'
```

## Verilog generation

`clash-ghc` is declared as a `build-tool-depends` in `openllm.cabal`, so Cabal fetches and builds the correct version automatically — no global install is needed.

Use `haskell/synth.sh` from the repository root (or `./synth.sh` from `haskell/`) to generate Verilog:

```shell
# Full synthesis (default)
./haskell/synth.sh model-nano
./haskell/synth.sh model-7b
./haskell/synth.sh model-13b
./haskell/synth.sh model-70b

# Hierarchical synthesis, bottom-up (optional — useful for isolating OOM failures)
# Each block runs in its own Clash process; stops at the first failure.
./haskell/synth.sh model-70b hierarchical
```

All model variants from `ModelConfig.hs` are supported:

| Flag         | dim  | heads (Q/KV) | layers | VocabSize | Notes                                   |
| ------------ | ---- | ------------ | ------ | --------- | --------------------------------------- |
| `model-nano` | 8    | 4/2          | 2      | 512       | Tiny dims, fast simulation tests        |
| `model-260k` | 64   | 8/4          | 5      | 512       | Default; 260K parameter reference model |
| `model-15m`  | 288  | 6/6          | 6      | 32000     | Requires `../data/stories15M.bin`       |
| `model-42m`  | 512  | 8/8          | 8      | 32000     | Requires `../data/stories42M.bin`       |
| `model-110m` | 768  | 12/12        | 12     | 32000     | Requires `../data/stories110M.bin`      |
| `model-7b`   | 4096 | 32/32        | 32     | 32000     | Synthesis only                          |
| `model-13b`  | 5120 | 40/40        | 40     | 32000     | Synthesis only                          |
| `model-70b`  | 7168 | 64/64        | 70     | 32000     | Synthesis only                          |

Output Verilog is written to the repository-root `temp/clash-verilog-<model>/` directory, with one subdirectory per block. This keeps generated RTL visible to host-side Vivado when Clash runs in Docker. Per-block logs (`clash-1-sampler.log`, etc.) are kept there for inspection.

Hierarchical mode synthesises five blocks independently, bottom-up:

| Step | Block             | Entry point                           |
| ---- | ----------------- | ------------------------------------- |
| 1    | Token sampler     | `Sampler.samplerTop`                  |
| 2    | Input embedding   | `InputEmbedding.inputEmbeddingTop`    |
| 3    | Output projection | `OutputProjection.logitsProjectorTop` |
| 4    | Layer runner      | `LayerRunner.layerRunnerTop`          |
| 5    | Full decoder      | `Decoder.topEntity`                   |

### Verified synthesis scale

Full Verilog generation has been successfully validated for all current synthesis-oriented configurations, including large Llama 2 class shapes:

* **`model-7b`** — validated
* **`model-13b`** — validated (**< 30 min** on a regular laptop)
* **`model-70b`** — validated (**~1 hour** on a regular laptop)

This is a useful data point for Clash users: even extremely large statically-typed transformer descriptions can still elaborate and normalize into synthesizable RTL in practical time.

### Memory and runtime notes

Clash normalization is RAM-intensive for large models, and runtime scales significantly with model size. However, the current structure is now robust enough that even very large variants can complete on commodity hardware.

* `model-nano` synthesises comfortably on a 32 GB machine.
* `model-7b`, `model-13b`, and `model-70b` have all been validated through full Verilog generation.
* If a full synthesis run fails on your machine, use **hierarchical mode** to isolate the bottleneck and reduce per-process memory pressure.

**Important:** “Verilog generation succeeded” means the Clash frontend completed elaboration/normalization and emitted RTL. It does **not** imply that downstream FPGA implementation is easy or practical at those scales without substantial architecture-specific optimization.

**Downstream EDA is out of scope for this repository.** FPGA implementation (LUT/FF/BRAM resource counts, timing closure, place-and-route) requires running the generated Verilog through a vendor tool such as Vivado (Xilinx/AMD) or Quartus (Intel/Altera). The design targets 400 MHz with an estimated ~512 DSP blocks, as noted in `PRODUCT.md`.

## FPGA mapping — Vivado exploratory results

### Target device

The part list available under the free Vivado WebPACK edition does not include the KV260's
exact `xck26-sfvc784-2LV-c` part. After reviewing all available parts, the recommended
target is **`xczu7ev-ffvc1156-3-e`** — the highest-tier device in the list and the best
fit for this design.

| Feature | Original target (ZU9EG) | Recommended (ZU7EV-3-E) |
| --- | --- | --- |
| DSPs | 2,520 | 1,728 |
| LUTs | ~274k | 230,400 |
| Speed grade | -1 / -2 | **-3** (highest available) |
| UltraRAM | varies | **96 blocks (32.4 Mb)** |
| Processors | Quad-core A53 | Quad-core A53 |

The ZU9EG has more DSPs and logic, but it is not in the WebPACK part list at all. The
ZU7EV-3-E compensates with the highest speed grade (critical for AXI streaming and
row-wise burst throughput) and 96 UltraRAM blocks, which are well-suited for KV cache
storage. The ZU5EG (`xczu5eg-sfvc784-2-e`) is the closest K26/KV260 proxy but offers
fewer resources and a lower speed grade — it is outclassed by the ZU7EV for this workload.


### Prototype device for Qwen3-1.7B

The Qwen3 work targets the **XC7V2000T** (Virtex-7), which AMD lists as available in the free Basic
tier from Vivado 2026.1. Compared with the ZU7EV it has about five times the LUTs and more DSPs
(2,160), but no UltraRAM, no embedded processor, DDR3 instead of DDR4, and a lower achievable clock.
`tools/elab.tcl` still targets the ZU7EV.

## Moving to Qwen3-1.7B

| | Llama 2 7B | Qwen3-1.7B |
| --- | --- | --- |
| Weights | 8-bit, ~7 GB | 4-bit, ~0.9 GB |
| Activations at the multipliers | 32-bit | INT8 |
| KV cache at 4K context | 32-bit, 4 GiB | INT8, 224 MiB |
| Estimated speed on one DDR3-1600 channel | ~1 token/s | 9–11 tokens/s |

The main changes are one shared compute engine in place of one per head, wider accumulators, the new
data formats, QK-Norm, and a new converter and tokenizer. Details, phases and open decisions are
in [doc/qwen3-plan.md](doc/qwen3-plan.md), and all sizes in [doc/qwen3-sizes.md](doc/qwen3-sizes.md).

---

## Simulation timing (260K model, all DRAM-backed)

Measured on `--temperature 0 --seed 123 "Hi"` with the 260K model (dim=64, 5 layers, 8Q/4KV heads, vocab=512).

### Stage durations per layer

| Stage | Cycles | Notes |
| ----- | ------ | ----- |
| **Per-layer total** | **~21,304–21,408** | layer 0 of each token is ~73 cycles longer (embedding fetch); grows by ~11 cycles per attended position |
| Output projection + sampling | ~5,776 | constant |
| **Per-token total** | **~112,370–337,273+** | grows with sequence length |

### Per-token cycle events (prompt `[1, 320, 417]` → `" H"`, `"i"`, `"b"`)

**Token 0 (BOS `"\n<s>\n"`, seq pos 0)**

| Layer | Start  | LayerDone | ffnOutput[0] |
| ----- | ------ | --------- | ------------ |
| 0     | 0      | 21,377    | 0.3445120    |
| 1     | 21,378 | 42,681    | 0.7466717    |
| 2     | 42,682 | 63,985    | 0.6990261    |
| 3     | 63,986 | 85,289    | 0.6362028    |
| 4     | 85,290 | 106,593   | 0.9739580    |

Ready pulse at cycle 112,471. Output token: `" H"`.

**Token 1 (`" H"`, seq pos 1)**

| Layer | Start   | LayerDone | ffnOutput[0] |
| ----- | ------- | --------- | ------------ |
| 0     | 112,371 | 133,757   | -0.1265802   |
| 1     | 133,758 | 155,072   | −0.1755199   |
| 2     | 155,073 | 176,387   | 0.1231260    |
| 3     | 176,388 | 197,702   | 0.7041912    |
| 4     | 197,703 | 219,017   | 1.7085981    |

Ready pulse at cycle 225,095. Output token: `"i"`.

**Token 2 (`"i"`, seq pos 2)**

| Layer | Start   | LayerDone | ffnOutput[0] |
| ----- | ------- | --------- | ------------ |
| 0     | 224,795 | 246,192   | 0.4645853    |
| 1     | 246,193 | 267,518   | 0.8394566    |
| 2     | 267,519 | 288,844   | 1.1951551    |
| 3     | 288,845 | 310,170   | 1.2482958    |
| 4     | 310,171 | 331,496   | 1.3672829    |

Ready pulse at cycle 337,874. Output token: `"b"`.

Generated tokens: `" H"`, `"i"`, `"b"` … (matching the gold-standard `" Hibo and Anna…"` output).

