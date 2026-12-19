"""Chat with a model in the terminal.

    uv run python chat.py                    # thinking mode
    uv run python chat.py --no-think
    uv run python chat.py --model ../data/<quantized model>

Type /new to start a new conversation, Ctrl-D to quit.
"""
import argparse
from pathlib import Path

import torch
from transformers import TextStreamer

from common import CONTEXT, ORIGINAL, THINKING_SAMPLING, load


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--model", type=Path, default=ORIGINAL)
    parser.add_argument("--no-think", action="store_true")
    args = parser.parse_args()
    tokenizer, model = load(args.model)
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    sampling = dict(THINKING_SAMPLING, temperature=0.7, top_p=0.8) if args.no_think else THINKING_SAMPLING
    messages = []
    while True:
        try:
            user = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if user == "/new":
            messages = []
            continue
        if not user:
            continue
        messages.append({"role": "user", "content": user})
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=not args.no_think)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        length = inputs.input_ids.shape[1]
        if length >= CONTEXT:
            print(f"The conversation no longer fits in {CONTEXT} tokens; type /new.")
            messages.pop()
            continue
        output = model.generate(**inputs, max_new_tokens=CONTEXT - length, streamer=streamer, **sampling)
        answer = tokenizer.decode(output[0, length:], skip_special_tokens=True)
        # Qwen3 expects earlier thinking to be left out of the history.
        messages.append({"role": "assistant", "content": answer.split("</think>")[-1].strip()})


if __name__ == "__main__":
    main()
