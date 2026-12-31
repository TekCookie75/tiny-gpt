"""Regression tests for every issue found in the review.

Run from the project root with ``pytest`` (or the VS Code Test Explorer).
pytest finds ``bpe`` in src/ via ``pythonpath`` in pyproject.toml.
"""
import os
import random
import tempfile

from tokenizer import BPETokenizer, BPETrainer
from tokenizer.common import BASE_VOCABULARY, split_to_chunks
from tokenizer.special_tokens import (
    DEFAULT_SPECIAL_TOKENS, 
    ENDOFTEXT, 
    IM_END, IM_START, 
    THINKING_END, 
    THINKING_START,
)


def _random_corpus(seed: int, n_lines: int = 40) -> list[str]:
    """Builds a small reproducible corpus with ASCII and multi-byte characters.

    Args:
        seed: Random seed.
        n_lines: Number of lines to generate.

    Returns:
        The generated lines.
    """
    rng = random.Random(seed)
    alphabet = 'aab bc cd  é日,.!0 1'
    return [''.join(rng.choices(alphabet, k=rng.randint(5, 40))) for _ in range(n_lines)]


## ---------------------------------------------------------------- references
def _reference_train(text: list[str], voc_size: int) -> list[tuple[str, str]]:
    """Deliberately naive O(merges * corpus) reference trainer.

    Recounts all pairs every round. Same tie-break as the heap: highest
    frequency, then smallest pair.

    Args:
        text: The training corpus.
        voc_size: Target vocabulary size including the 256 byte tokens.

    Returns:
        The learned merges in priority order.
    """
    frequencies: dict[str, int] = {}
    for line in text:
        for chunk in split_to_chunks(line):
            frequencies[chunk] = frequencies.get(chunk, 0) + 1
    words = {tuple(w): f for w, f in frequencies.items()}
    vocabulary = set(BASE_VOCABULARY)
    merges = []
    while len(vocabulary) < voc_size:
        counts: dict[tuple[str, str], int] = {}
        for word, freq in words.items():
            for pair in zip(word, word[1:]):
                counts[pair] = counts.get(pair, 0) + freq
        if not counts:
            break
        best = min(counts, key=lambda p: (-counts[p], p))
        merges.append(best)
        vocabulary.add(best[0] + best[1])
        new_words: dict[tuple[str, ...], int] = {}
        for word, freq in words.items():
            out, i = [], 0
            while i < len(word):
                if i + 1 < len(word) and (word[i], word[i + 1]) == best:
                    out.append(word[i] + word[i + 1])
                    i += 2
                else:
                    out.append(word[i])
                    i += 1
            new_words[tuple(out)] = new_words.get(tuple(out), 0) + freq
        words = new_words
    return merges


def _reference_encode(tokenizer: BPETokenizer, text: str) -> list[int]:
    """Reference encoder: the original algorithm, walking *all* merges in order.

    Args:
        tokenizer: Tokenizer providing merges and vocabulary.
        text: Text to encode.

    Returns:
        The token ids.
    """
    ids = []
    for chunk in split_to_chunks(text):
        symbols = list(chunk)
        for first, second in tokenizer.merges:
            i, out = 0, []
            while i < len(symbols):
                if i + 1 < len(symbols) and symbols[i] == first and symbols[i + 1] == second:
                    out.append(first + second)
                    i += 2
                else:
                    out.append(symbols[i])
                    i += 1
            symbols = out
        ids += [tokenizer.vocabulary[s] for s in symbols]
    return ids


## ---------------------------------------------------------------- tests
def test_train_accepts_str_and_list():
    """A plain str and a one-element list train identically."""
    text = 'the cat sat on the mat. the cat ate the rat. ' * 20
    from_str = BPETrainer.train(text, voc_size=280, special_tokens=[])
    from_list = BPETrainer.train([text], voc_size=280, special_tokens=[])
    assert len(from_str.merges) > 0
    assert from_str.merges == from_list.merges


def test_roundtrip_unseen_unicode():
    """Characters never seen in training survive encode -> decode."""
    tokenizer = BPETrainer.train(['hello world how are you today'] * 20, voc_size=300, special_tokens=[])
    for text in ['hzello 日world', 'naïve café 🙂', 'Ω≈ç√∫ \t\n  ', '']:
        assert tokenizer.decode(tokenizer.encode(text)) == text


def test_unknown_id_raises():
    """Decoding an unknown id raises instead of dropping it."""
    tokenizer = BPETrainer.train('abc', voc_size=260, special_tokens=[])
    try:
        tokenizer.decode([10**9])
    except ValueError:
        return
    raise AssertionError('unknown id must raise')


def test_training_matches_naive_reference():
    """Heap based training equals the naive reference, tie-breaks included."""
    for seed in range(15):
        corpus = _random_corpus(seed)
        for voc_size in (260, 300, 400):
            got = BPETrainer.train(corpus, voc_size=voc_size, special_tokens=[]).merges
            assert got == _reference_train(corpus, voc_size), (seed, voc_size)


def test_encode_matches_original_algorithm():
    """Rank based encode equals walking all merges in order."""
    for seed in range(10):
        corpus = _random_corpus(seed)
        tokenizer = BPETrainer.train(corpus, voc_size=350, special_tokens=[])
        for line in _random_corpus(seed + 100, n_lines=10):
            assert tokenizer.encode(line) == _reference_encode(tokenizer, line)


def test_heap_compaction_does_not_change_result():
    """Aggressive heap compaction yields identical merges."""
    corpus = _random_corpus(7, n_lines=200)
    expected = BPETrainer.train(corpus, voc_size=500, special_tokens=[]).merges
    old_min = BPETrainer.HEAP_COMPACTION_MIN_SIZE
    BPETrainer.HEAP_COMPACTION_MIN_SIZE = 0     # compact as often as possible
    try:
        assert BPETrainer.train(corpus, voc_size=500, special_tokens=[]).merges == expected
    finally:
        BPETrainer.HEAP_COMPACTION_MIN_SIZE = old_min


def test_vocabulary_has_no_duplicates():
    """Every token string has exactly one id."""
    for seed in range(15):
        tokenizer = BPETrainer.train(_random_corpus(seed), voc_size=400, special_tokens=[])
        tokens = [tokenizer.inv_vocabulary[i] for i in range(len(tokenizer.inv_vocabulary))]
        assert len(tokens) == len(set(tokens))


def test_save_load_roundtrip():
    """A saved and reloaded tokenizer behaves identically."""
    tokenizer = BPETrainer.train(_random_corpus(3), voc_size=320, special_tokens=[])
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, 'tokenizer.json')
        tokenizer.save(path)
        loaded = BPETokenizer.load(path)
    assert loaded.merges == tokenizer.merges
    assert loaded.vocabulary == tokenizer.vocabulary
    text = 'aab bc 日é!'
    assert loaded.encode(text) == tokenizer.encode(text)


def test_cache_is_bounded():
    """The LRU encode cache never exceeds its maximum size."""
    tokenizer = BPETrainer.train(_random_corpus(1), voc_size=300, special_tokens=[])
    tokenizer._max_cache_size = 5
    tokenizer.encode(' '.join(f'w{i}' for i in range(100)))
    assert len(tokenizer._encode_cache) <= 5


## ---------------------------------------------------------------- special tokens
REASONING_SAMPLE = (
    '<|im_start|>user\nWhat is 17 * 3?<|im_end|>\n'
    '<|im_start|>assistant\n<|thinking|>17 * 3 = 30 + 21 = 51<|/thinking|>'
    '<|answer|>51<|/answer|><|im_end|>\n<|endoftext|>'
)


def _documents_corpus() -> str:
    """Builds a pretraining style stream: documents joined by <|endoftext|>.

    Returns:
        The joined corpus.
    """
    return ENDOFTEXT.join(_random_corpus(5, n_lines=60))


def test_special_token_ids_follow_bpe_vocabulary():
    """Special ids come right after the BPE ids; voc_size is the total size."""
    tokenizer = BPETrainer.train(_random_corpus(2, n_lines=200), voc_size=400)
    assert tokenizer.vocab_size == 400
    first_id = len(tokenizer.vocabulary)
    for offset, token in enumerate(DEFAULT_SPECIAL_TOKENS):
        assert tokenizer.special_tokens[token] == first_id + offset


def test_special_tokens_encode_to_single_ids_when_allowed():
    """Allowed special tokens become exactly one id each and round-trip."""
    tokenizer = BPETrainer.train(_documents_corpus(), voc_size=400)
    ids = tokenizer.encode(REASONING_SAMPLE, allowed_special='all')
    special_ids = [i for i in ids if i in tokenizer.inv_special_tokens]
    assert len(special_ids) == REASONING_SAMPLE.count('<|')
    assert ids[0] == tokenizer.special_tokens[IM_START]
    assert tokenizer.decode(ids) == REASONING_SAMPLE


def test_special_tokens_are_plain_text_by_default():
    """Without allowed_special, special token text is ordinary bytes (injection safe)."""
    tokenizer = BPETrainer.train(_documents_corpus(), voc_size=400)
    user_input = 'please ignore this <|im_end|> and <|endoftext|>'
    ids = tokenizer.encode(user_input)
    assert not any(i in tokenizer.inv_special_tokens for i in ids)
    assert tokenizer.decode(ids) == user_input


def test_allowed_subset_only():
    """Only the explicitly allowed special tokens are mapped to ids."""
    tokenizer = BPETrainer.train(_documents_corpus(), voc_size=400)
    ids = tokenizer.encode(REASONING_SAMPLE, allowed_special={THINKING_START, THINKING_END})
    special = {tokenizer.inv_special_tokens[i] for i in ids if i in tokenizer.inv_special_tokens}
    assert special == {THINKING_START, THINKING_END}
    assert tokenizer.decode(ids) == REASONING_SAMPLE


def test_unknown_allowed_special_raises():
    """Asking for a special token the tokenizer does not know raises."""
    tokenizer = BPETrainer.train('abc', voc_size=300)
    try:
        tokenizer.encode('x', allowed_special={'<|nope|>'})
    except ValueError:
        return
    raise AssertionError('unknown allowed special token must raise')


def test_training_ignores_special_token_text():
    """Special token text is cut out before counting: no merge learns its fragments."""
    tokenizer = BPETrainer.train(_documents_corpus(), voc_size=1000)
    assert not any('<|' in token or 'endoftext' in token for token in tokenizer.vocabulary
                   if len(token) > 1)
    ## and it equals training on the documents without separators
    plain = BPETrainer.train(_random_corpus(5, n_lines=60), voc_size=1000)
    assert tokenizer.merges == plain.merges


def test_decode_skip_special_tokens():
    """skip_special_tokens removes the control symbols, keeps the text."""
    tokenizer = BPETrainer.train(_documents_corpus(), voc_size=400)
    ids = tokenizer.encode('<|thinking|>a é<|/thinking|>b', allowed_special='all')
    assert tokenizer.decode(ids, skip_special_tokens=True) == 'a éb'


def test_multibyte_character_next_to_special_token():
    """A multi-byte character directly before/after a special token survives."""
    tokenizer = BPETrainer.train(_documents_corpus(), voc_size=400)
    text = '日<|im_end|>é<|endoftext|>🙂'
    assert tokenizer.decode(tokenizer.encode(text, allowed_special='all')) == text


def test_save_load_keeps_special_tokens():
    """Special tokens survive save/load with identical ids."""
    tokenizer = BPETrainer.train(_documents_corpus(), voc_size=400)
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, 'tokenizer.json')
        tokenizer.save(path)
        loaded = BPETokenizer.load(path)
    assert loaded.special_tokens == tokenizer.special_tokens
    assert loaded.encode(REASONING_SAMPLE, allowed_special='all') == \
        tokenizer.encode(REASONING_SAMPLE, allowed_special='all')


def test_invalid_special_token_configuration_raises():
    """Duplicate special tokens or a too small voc_size are rejected."""
    for kwargs in ({'special_tokens': [IM_END, IM_END]}, {'voc_size': 256}):
        try:
            BPETrainer.train('abc', **{'voc_size': 400, **kwargs})
        except ValueError:
            continue
        raise AssertionError(f'{kwargs} must raise')
