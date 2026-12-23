"""How well does a language model compress text?

A token the model gives probability p costs -log2(p) bits under an ideal
arithmetic coder. Add that up over a text and you have its compressed size,
without having to write the coder.

    python shannon.py                 # built-in samples
    python shannon.py notes.txt       # your own files
    python shannon.py notes.txt --top 15   # also show the most surprising tokens
"""
import argparse
import gzip
import lzma
import math
import random
import string
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SAMPLES = {
    "plain english": (
        "The morning was cold and quiet. He made a pot of coffee, sat down by the "
        "window and watched the snow fall on the empty street. Nobody had driven "
        "past yet, and the whole neighborhood looked like it was still asleep. "
        "After a while the kids came downstairs and asked what was for breakfast."
    ),
    "python code": (
        "def mean(values):\n    total = 0\n    for value in values:\n"
        "        total += value\n    return total / len(values)\n\n"
        "def variance(values):\n    m = mean(values)\n"
        "    return sum((v - m) ** 2 for v in values) / len(values)\n"
    ),
    "repetition": "the cat sat on the mat. " * 12,
    "random letters": "".join(
        random.Random(0).choices(string.ascii_lowercase + " ", k=300)
    ),
}


def token_bits(text, model, tokenizer):
    """Return [(token_text, bits)], predicting each token from those before it."""
    ids = tokenizer(text, add_special_tokens=False, verbose=False).input_ids
    # Start from a BOS/EOS token so the first real token has a cost too.
    start = tokenizer.bos_token_id
    if start is None:
        start = tokenizer.eos_token_id
    window = min(getattr(model.config, "max_position_embeddings", 1024), 1024)
    stride = window // 2

    bits = []
    done = 0
    while done < len(ids):
        # Re-feed up to half a window of context, then score the next tokens.
        context = ([start] + ids[:done])[-stride:]
        target = ids[done : done + window - len(context)]
        inputs = torch.tensor([context + target], device=model.device)
        with torch.inference_mode():
            logits = model(inputs).logits[0]
        # The logits at position i predict the token at position i + 1.
        first = len(context) - 1
        logp = torch.log_softmax(logits[first : first + len(target)].float(), dim=-1)
        picked = logp[torch.arange(len(target)), torch.tensor(target)]
        bits += (-picked / math.log(2)).tolist()
        done += len(target)
    return [(tokenizer.decode([i]), b) for i, b in zip(ids, bits)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument("--model", default="gpt2", help="Hugging Face name or local path")
    parser.add_argument("--top", type=int, default=0, help="show the N most surprising tokens")
    args = parser.parse_args()

    texts = {p.name: p.read_text(encoding="utf-8") for p in args.files} or SAMPLES
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model).eval()

    print("Bits per character (lower is better, raw ASCII is 8)\n")
    print(f"{'text':<20}{'chars':>8}{'gzip':>8}{'xz':>8}{'model':>8}")
    for name, text in texts.items():
        if not text:
            print(f"{name[:19]:<20}   (empty, skipped)")
            continue
        raw = text.encode("utf-8")
        scored = token_bits(text, model, tokenizer)
        sizes = [
            len(gzip.compress(raw, 9)) * 8,
            len(lzma.compress(raw, preset=9)) * 8,
            sum(b for _, b in scored),
        ]
        print(f"{name[:19]:<20}{len(text):>8}" + "".join(f"{s / len(text):>8.2f}" for s in sizes))
        for token, b in sorted(scored, key=lambda t: -t[1])[: args.top]:
            print(f"    {b:6.1f} bits  {token!r}")


if __name__ == "__main__":
    main()
