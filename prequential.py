"""Prequential coding: compress a text with a model that starts out blank.

For every byte: predict it from what came before, pay -log2(p) bits, and only
then learn from it. A decoder can run the same loop and rebuild the same model
step by step, so the model itself never has to be sent.

The model just counts: which byte tends to follow the last 0, 1, ... N bytes.
Counts from short contexts back up the longer ones (Witten-Bell smoothing).

    python prequential.py                      # Python's own docs as sample text
    python prequential.py notes.txt            # your own file
    python prequential.py notes.txt --order 3  # shorter memory
"""
import argparse
import gzip
import lzma
import math
from pathlib import Path


class CountingModel:
    def __init__(self, order=5):
        self.order = order
        self.counts = {}  # context -> {next byte: times seen}
        self.totals = {}  # context -> total times seen

    def contexts(self, history):
        """Shortest context first: b'', the last byte, the last two bytes..."""
        n = len(history)
        return [history[n - k :] for k in range(min(self.order, n) + 1)]

    def prob(self, contexts, byte):
        p = 1 / 256  # knows nothing: every byte is equally likely
        for context in contexts:
            seen = self.counts.get(context)
            if seen is None:
                break  # longer contexts can't have been seen either
            kinds = len(seen)
            p = (seen.get(byte, 0) + kinds * p) / (self.totals[context] + kinds)
        return p

    def learn(self, contexts, byte):
        for context in contexts:
            seen = self.counts.setdefault(context, {})
            seen[byte] = seen.get(byte, 0) + 1
            self.totals[context] = self.totals.get(context, 0) + 1


def prequential_bits(data, order=5):
    """Return the cost in bits of each byte."""
    model = CountingModel(order)
    bits = []
    for i, byte in enumerate(data):
        contexts = model.contexts(data[max(0, i - order) : i])
        bits.append(-math.log2(model.prob(contexts, byte)))  # predict and pay
        model.learn(contexts, byte)  # then learn
    return bits


def sample_text():
    from pydoc_data.topics import topics  # ships with Python

    return "\n".join(topics[name] for name in sorted(topics)).encode("utf-8")[:300_000]


def plot(chunks, step, gzip_rate, name, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, surface = "#0b0b0b", "#52514e", "#fcfcfb"
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150, facecolor=surface)
    ax.set_facecolor(surface)
    x = [(i + 0.5) * step / 1000 for i in range(len(chunks))]
    ax.plot(x, chunks, color="#2a78d6", linewidth=2, solid_capstyle="round")
    ax.axhline(gzip_rate, color=muted, linewidth=1)
    ax.annotate(f"gzip, whole file: {gzip_rate:.2f}", (1, gzip_rate), xytext=(0, 5),
                xycoords=("axes fraction", "data"), textcoords="offset points",
                ha="right", color=muted)
    ax.set_xlim(0, len(chunks) * step / 1000)
    ax.set_ylim(0, max(chunks + [gzip_rate]) * 1.1)
    ax.set_xlabel("Text read so far (thousands of bytes)", color=muted)
    ax.set_ylabel("Bits per byte", color=muted)
    ax.set_title(f"Cost of each new byte as the model learns: {name}", loc="left", color=ink)
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=muted, length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.tight_layout()
    fig.savefig(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file", nargs="?", type=Path)
    parser.add_argument("--order", type=int, default=5, help="longest context, in bytes")
    parser.add_argument("--plot", type=Path, default=Path("learning_curve.png"))
    args = parser.parse_args()
    if args.order < 0:
        parser.error("--order can't be negative")

    data = args.file.read_bytes() if args.file else sample_text()
    name = args.file.name if args.file else "Python docs"
    if not data:
        parser.error("the file is empty")

    bits = prequential_bits(data, args.order)
    n = len(data)
    gzip_rate = len(gzip.compress(data, 9)) * 8 / n
    print(f"{name}: {n:,} bytes. Bits per byte, lower is better:\n")
    print(f"  gzip          {gzip_rate:.2f}")
    print(f"  xz            {len(lzma.compress(data, preset=9)) * 8 / n:.2f}")
    print(f"  prequential   {sum(bits) / n:.2f}   (everything, including the clumsy start)")
    tenth = max(1, n // 10)
    print(f"    first 10%   {sum(bits[:tenth]) / tenth:.2f}")
    print(f"    last 10%    {sum(bits[-tenth:]) / tenth:.2f}")

    step = max(1, n // 60)
    chunks = [sum(bits[i : i + step]) / step for i in range(0, n - step + 1, step)]
    try:
        plot(chunks, step, gzip_rate, name, args.plot)
        print(f"\nChart saved to {args.plot}")
    except ImportError:
        print("\nFor the chart: pip install matplotlib")


if __name__ == "__main__":
    main()
