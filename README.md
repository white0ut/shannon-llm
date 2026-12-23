# shannon-llm

How well does a language model compress text?

A token the model gives probability `p` costs `-log2(p)` bits under an ideal
arithmetic coder. This script adds that up over a text and compares the result
with gzip and xz, in bits per character.

## Run it

```
pip install -r requirements.txt
python shannon.py
```

The first run downloads GPT-2 small (about 500 MB). It runs on a CPU.

```
python shannon.py notes.txt                  # your own files (UTF-8 text)
python shannon.py notes.txt --top 15         # show the most surprising tokens
python shannon.py --model gpt2-medium        # try a bigger model
```

## Reading the numbers

- Lower is better. Raw ASCII is 8 bits per character.
- Random letters (26 letters plus space) can't average below about
  log2(27) = 4.75, whatever the model.
- gzip and xz add a fixed header, which makes them look bad on short texts.
  Use files of at least 100 KB or so for a fair comparison.
- The model's size isn't counted. Whoever decompresses needs the same model.
- This is the ideal size. A real arithmetic coder comes very close to it, but
  there is no encoder or decoder here yet.
- Famous texts may be in the model's training data, which flatters the score.
  Something you wrote yourself is a better test.
