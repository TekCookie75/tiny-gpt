# Creating a Large Language Model from Scratch

Building a small *reasoning* language model from the ground up, one component at a time: from the tokenizer to attention, training loops and, finally, a model that runs locally.

The goal of this repository is understanding, not competing with production models. Every component is first derived and explained, then implemented in plain Python or PyTorch, without high-level libraries that hide the interesting parts. Each step comes with a blog post on [tekcookie75.github.io](https://tekcookie75.github.io/).

## Why?

LLMs have become part of everyday work, and with that comes dependence. Access to hosted models can be restricted at any time, and even open-weight models leave us dependent on someone else's release and training choices. Building a model yourself is the best way to understand what actually happens inside one, and to be able to run one that you fully control.

## Roadmap

| Status | Part | Topic |
|:---:|---|---|
| ✅ | I | **Tokenizer**: byte-level Byte-Pair-Encoding (BPE) with special tokens for chat and reasoning |
| 🚧 | II | **Attention, derived**: scaled dot-product attention from first principles (on paper) |
| ⬜ | III | **Attention in PyTorch**: single head, multi-head and causal masking |
| ⬜ | IV | **Datasets**: turning a text corpus into packed streams of token ids |
| ⬜ | V | **Training loop**: loss, optimizer, learning-rate schedule, checkpoints |
| ⬜ | … | The rest of the transformer block, pretraining, fine-tuning for chat and reasoning |
| ⬜ | … | Hosting the trained model locally |

✅ done · 🚧 in progress · ⬜ planned

## Part I: The Tokenizer (`bpe/`)

A byte-level BPE tokenizer in the style of GPT-2, written from scratch in pure Python.

**Features**

- **Byte-level:** any Unicode text can be encoded without an unknown-token marker. Every text is representable by the 256 byte tokens.
- **GPT-2 pre-tokenization:** text is split into words with the GPT-2 regular expression before BPE runs.
- **Efficient training:** each merge only touches the words that contain the merged pair. Training uses a doubly linked list per word, an index from pairs to words, and a heap with lazy deletion. It learns exactly the same merges as the naive algorithm, which recounts every pair after each merge.
- **Fast encoding:** merges are applied by rank through a lookup table, so the cost does not depend on the vocabulary size. An LRU cache stores the tokens of frequent words.
- **Special tokens for chat and reasoning:** `<|endoftext|>`, `<|pad|>`, ChatML turns (`<|im_start|>`, `<|im_end|>`), `<|thinking|>`, `<|answer|>`, tool call and tool result tokens, plus 16 reserved placeholders.
- **Protection against format injection:** special tokens are recognized only when explicitly allowed. A user who types `<|im_end|>` gets ordinary text tokens, not a control token.
- **Save / load** to a single JSON file.

**Module overview**

| File | Content |
|---|---|
| `bpe/common.py` | Shared by training and encoding: pre-tokenization, byte conversion, linked-list symbols |
| `bpe/trainer.py` | `BPETrainer`: learns the merges from a corpus |
| `bpe/tokenizer.py` | `BPETokenizer`: encode, decode, save, load |
| `bpe/special_tokens.py` | The control tokens for chat, reasoning and tool use |

📖 Blog post: [Creating a Large Language Model from Scratch, Part I: Creating a Tokenizer](https://tekcookie75.github.io/2026-09-05-Creating-Large-Language-Model-from-Scratch-Part-I/)

## Getting Started

**Requirements:** Python 3.10 or newer, and the [`regex`](https://pypi.org/project/regex/) package. Python's built-in `re` does not support the Unicode classes `\p{L}` and `\p{N}` used by the pre-tokenizer.

```bash
git clone https://github.com/<your-user>/<your-repo>.git
cd <your-repo>
pip install regex
```

### Train a tokenizer

```python
from bpe import BPETrainer, BPETokenizer

corpus = open("corpus.txt", encoding="utf-8").read()

# voc_size counts everything: 256 byte tokens + learned merges + special tokens
tokenizer = BPETrainer.train(corpus, voc_size=4096)
tokenizer.save("tokenizer.json")
```

`train` also accepts a list of strings, e.g. one per document. To train without any special tokens, pass `special_tokens=[]`.

### Encode and decode

```python
tokenizer = BPETokenizer.load("tokenizer.json")

ids = tokenizer.encode("Nihongo 日本語 desu")
print(tokenizer.decode(ids))           # 'Nihongo 日本語 desu'
print(tokenizer.encode_to_tokens("The theatre"))   # the tokens as (byte) strings, for debugging
print(tokenizer.vocab_size)            # rows needed in the embedding matrix
```

### Special tokens

```python
text = "<|thinking|>hm<|/thinking|>"

tokenizer.encode(text)                               # default: plain text, many ordinary tokens
ids = tokenizer.encode(text, allowed_special="all")  # [<|thinking|> id, ..., <|/thinking|> id]
tokenizer.decode(ids, skip_special_tokens=True)      # 'hm'
```

Only pass `allowed_special` for text that **you** formatted, such as a chat template or document separators. Never pass it for raw user input.

## Repository Structure

```
.
├── bpe/                 # Part I: byte-level BPE tokenizer
│   ├── __init__.py
│   ├── common.py
│   ├── special_tokens.py
│   ├── tokenizer.py
│   └── trainer.py
└── README.md
```

New folders will be added as the next parts are implemented.

## Blog Series

1. [From Prompt to Prediction](https://tekcookie75.github.io/2026-03-28-From-Prompt-to-Prediction/): a high-level intuition of how LLM inference works
2. [Part I: Creating a Tokenizer](https://tekcookie75.github.io/2026-09-05-Creating-Large-Language-Model-from-Scratch-Part-I/)
3. Part II: Deriving Attention *(coming soon)*

