"""Measure a model: perplexity, thinking-mode accuracy, and reference logits.

    uv run python evaluate.py perplexity
    uv run python evaluate.py thinking --per-set 20
    uv run python evaluate.py logits

Results go to data/results/<name>/. The thinking run is saved after every batch
and resumes where it stopped.
"""
import argparse
import json
import math
import re
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

from common import CONTEXT, DATA, ORIGINAL, THINKING_SAMPLING, load, problems, wikitext

INSTRUCTION = "\nPlease reason step by step, and put your final answer within \\boxed{}."
LOGITS_PROMPT = "Explain in two sentences why the sky is blue."


@torch.inference_mode()
def perplexity(args, out):
    tokenizer, model = load(args.model)
    ids = tokenizer(wikitext(), return_tensors="pt").input_ids[0]
    total, count = 0.0, 0
    for w in range(args.windows):
        window = ids[w * args.window:(w + 1) * args.window].to(model.device)[None]
        hidden = model.model(window).last_hidden_state[0, :-1]
        targets = window[0, 1:]
        # The full logits of a window would need over 1 GB.
        for h, t in zip(hidden.split(256), targets.split(256)):
            logits = model.lm_head(h).float()
            total += torch.nn.functional.cross_entropy(logits, t, reduction="sum").item()
            count += len(t)
    result = dict(perplexity=math.exp(total / count), tokens=count,
                  window=args.window, windows=args.windows, text="wikitext-2-raw-v1 test")
    (out / "perplexity.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


def final_answer(text):
    """The last \\boxed{} after the thinking block, or None."""
    if "</think>" not in text:
        return None
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", text.split("</think>")[-1])
    return re.sub(r"[\s,$]|\\[!,]", "", boxed[-1]) if boxed else None


def is_correct(given, expected):
    try:
        return given is not None and float(given) == float(expected)
    except ValueError:
        return False


def summarise(rows):
    summary = {}
    for name in sorted({r["id"].split("-")[0] for r in rows}) + ["all"]:
        part = [r for r in rows if name == "all" or r["id"].startswith(name + "-")]
        summary[name] = dict(
            problems=len(part),
            correct=sum(r["correct"] for r in part),
            unfinished=sum(not r["finished"] for r in part),
            mean_tokens=round(sum(r["tokens"] for r in part) / len(part)),
            max_tokens=max(r["tokens"] for r in part),
        )
    return summary


@torch.inference_mode()
def thinking(args, out):
    path = out / "thinking.jsonl"
    rows = [json.loads(line) for line in open(path)] if path.exists() else []
    wanted = problems(args.per_set)
    done = {r["id"] for r in rows}
    todo = [p for p in wanted if p["id"] not in done]
    if todo:
        tokenizer, model = load(args.model)
        stops = set(model.generation_config.eos_token_id)
    for start in range(0, len(todo), args.batch):
        batch = todo[start:start + args.batch]
        prompts = [tokenizer.apply_chat_template(
            [{"role": "user", "content": p["question"] + INSTRUCTION}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True) for p in batch]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        length = inputs.input_ids.shape[1]
        torch.manual_seed(args.seed + start)
        began = time.time()
        generated = model.generate(**inputs, max_new_tokens=args.context - length,
                                   **THINKING_SAMPLING)[:, length:].tolist()
        seconds = time.time() - began
        with open(path, "a") as f:
            for p, tokens in zip(batch, generated):
                end = next((i for i, t in enumerate(tokens) if t in stops), None)
                text = tokenizer.decode(tokens[:end], skip_special_tokens=False)
                given = final_answer(text)
                row = dict(id=p["id"], expected=p["answer"], given=given,
                           correct=is_correct(given, p["answer"]), finished=end is not None,
                           tokens=len(tokens) if end is None else end, text=text)
                rows.append(row)
                f.write(json.dumps(row) + "\n")
        print(f"{start + len(batch)}/{len(todo)}  {seconds:.0f}s  {len(generated[0])} steps  "
              + " ".join(f"{r['id']}:{'ok' if r['correct'] else 'WRONG'}"
                         for r in rows[-len(batch):]), flush=True)
    ids = {p["id"] for p in wanted}
    summary = summarise([r for r in rows if r["id"] in ids])
    (out / "thinking.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


@torch.inference_mode()
def logits(args, out):
    """Full-precision logits for a short fixed prompt, computed in float32 on the CPU."""
    tokenizer, model = load(args.model, device="cpu", dtype=torch.float32)
    text = tokenizer.apply_chat_template([{"role": "user", "content": LOGITS_PROMPT}],
                                         tokenize=False, add_generation_prompt=True)
    ids = tokenizer(text, return_tensors="pt").input_ids
    values = model(ids).logits[0]
    save_file({"input_ids": ids[0], "logits": values}, out / "logits.safetensors")
    print(tuple(values.shape), "next token:", repr(tokenizer.decode(values[-1].argmax())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("what", choices=["perplexity", "thinking", "logits"])
    parser.add_argument("--model", type=Path, default=ORIGINAL)
    parser.add_argument("--name", help="results folder (default: name of the model folder)")
    parser.add_argument("--windows", type=int, default=40)
    parser.add_argument("--window", type=int, default=2048)
    parser.add_argument("--per-set", type=int, default=20)
    parser.add_argument("--batch", type=int, default=4, help="4 full contexts fit in 8 GB")
    parser.add_argument("--context", type=int, default=CONTEXT)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    out = DATA / "results" / (args.name or args.model.resolve().name)
    out.mkdir(parents=True, exist_ok=True)
    {"perplexity": perplexity, "thinking": thinking, "logits": logits}[args.what](args, out)
