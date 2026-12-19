# Quantized model in Python

Phase 1 of the [implementation plan](../doc/qwen3-plan.md): the original Qwen3-1.7B as a baseline, and
later our 4-bit version of it. Needs [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU with 8 GB.

```shell
cd python
uv sync
uv run hf download Qwen/Qwen3-1.7B --local-dir ../data/qwen3-1.7b   # about 4 GB

uv run python chat.py                              # talk to the model
uv run python evaluate.py perplexity
uv run python evaluate.py logits                   # reference logits, float32
uv run python evaluate.py thinking --per-set 20    # GSM8K and MATH-500 problems
```

Models, test sets and results are kept in `data/`, which git ignores.

Thinking answers are sampled with the settings Qwen recommends, so a score on a few dozen problems is
noisy: compare models on the same problems, and treat differences of a few answers as no difference.
