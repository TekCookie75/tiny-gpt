"""Shared building blocks for BPETrainer and BPETokenizer.

Both classes must pre-tokenize and byte-encode text in *exactly* the same
way, otherwise the merges learned during training do not match what the
tokenizer sees at encode time. Keeping this in one module guarantees that.

Attributes:
    GPT2_SPLIT_PATTERN (str): GPT-2 style regular expression used to split
        text into pre-tokens (chunks).
    GPT2_SPLIT_REGEX (regex.Pattern): Compiled form of GPT2_SPLIT_PATTERN.
    BASE_VOCABULARY (list[str]): The 256 byte tokens chr(0) .. chr(255).
"""
from __future__ import annotations   # lazy annotations: 're.Pattern' is never evaluated at runtime

from collections.abc import Iterable
from dataclasses import dataclass
import regex as re


## Regex based pattern to split text
## into pre-tokens
# - 's|'t|'re|'ve|'m|'ll|'d — common English contractions get split off as their own chunk (so "don't" → "don", "'t"),
#   because a raw apostrophe run is ambiguous otherwise.
# - ?\p{L}+ — an optional leading space, followed by one or more Unicode letters (\p{L} = "any kind of letter from any language").
#   This is a whole word, e.g. " Hello".
# - ?\p{N}+ — an optional leading space followed by one or more Unicode digits, e.g. " 123".
#   Numbers are split from letters so "abc123" doesn't become one indivisible chunk.
# - ?[^\s\p{L}\p{N}]+ — an optional leading space followed by one or more characters that are not whitespace, letters, or numbers
#   i.e., punctuation/BPSymbols, e.g. " !!" or ",".
# - \s+(?!\S) — a run of whitespace not followed by a non-whitespace char (i.e., trailing whitespace at the very end of the string,
#   or whitespace before another whitespace) — handled as its own chunk.
# - \s+ — catch-all for any remaining whitespace run (e.g. multiple spaces/newlines before a word, since the single-leading-space
#   cases above only eat one space).
GPT2_SPLIT_PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

## compile once at import time instead of passing the
## pattern string to re.findall() on every call.
GPT2_SPLIT_REGEX = re.compile(GPT2_SPLIT_PATTERN)

## The base vocabulary chr(0) .. chr(255)
BASE_VOCABULARY: list[str] = [chr(val) for val in range(256)]


def to_byte_string(chunk: str) -> str:
    """Converts text into its byte string (one character per UTF-8 byte).

    Example: 'é' -> '\\xc3\\xa9'.

    Args:
        chunk: Arbitrary Unicode text, usually one pre-token.

    Returns:
        A str whose characters all lie in chr(0) .. chr(255), one per
        UTF-8 byte of ``chunk``.
    """
    ## Trick: 'latin-1' maps byte b <-> code point b one-to-one for all 256 values.
    ## So chunk.encode('utf-8').decode('latin-1')
    ## yields a str in which every character is one UTF-8 byte:
    ##      'é'  -> b'\xc3\xa9' -> '\xc3\xa9'   (2 symbols, both in 0..255)
    ##      '日' -> b'\xe6\x97\xa5' -> '\xe6\x97\xa5' (3 symbols)
    return chunk.encode('utf-8').decode('latin-1')


def from_byte_string(byte_string: str) -> str:
    """Converts a byte string back into regular Unicode text.

    Inverse of :func:`to_byte_string`. Uses ``errors='replace'`` because a
    token id sequence can legally be cut in the middle of a multi-byte
    character (e.g. when decoding a single token); strict decoding would
    raise there.

    Args:
        byte_string: A str with one character per byte (chr(0) .. chr(255)).

    Returns:
        The UTF-8 decoded text. Invalid byte sequences become U+FFFD.
    """
    # reverse operation from to_byte_string()
    return byte_string.encode('latin-1').decode('utf-8', errors='replace')


def split_to_chunks(text: str) -> list[str]:
    """Splits text into pre-tokens and converts each into its byte string.

    Pre-tokenization runs on the *original* text, because the regex needs
    real Unicode letters/digits for \\p{L} and \\p{N}. Only afterwards is
    every chunk turned into its byte string.

    Args:
        text: Arbitrary Unicode text.

    Returns:
        The list of chunks, each as a byte string.
    """
    return [to_byte_string(chunk) for chunk in GPT2_SPLIT_REGEX.findall(text)]


def build_special_regex(special_tokens: Iterable[str]) -> re.Pattern | None:
    """Builds a regex that finds the given special tokens in text.

    The alternatives are sorted longest first: regex alternation takes the
    first alternative that matches, not the longest one. If one special
    token were a prefix of another (e.g. '<|a' and '<|ab|>'), the shorter one
    would otherwise win and cut the longer one apart.

    Args:
        special_tokens: The special token strings to look for.

    Returns:
        A compiled pattern with *one capture group*, so that ``split()``
        keeps the matched special tokens, or None if there are no tokens.
    """
    alternatives = sorted(special_tokens, key=len, reverse=True)
    if not alternatives:
        return None
    return re.compile('(' + '|'.join(re.escape(token) for token in alternatives) + ')')


def split_on_special_tokens(text: str, special_regex: re.Pattern | None) -> list[tuple[str, bool]]:
    """Cuts text into ordinary parts and special tokens.

    Must run before GPT2_SPLIT_REGEX, otherwise the pre-tokenizer would
    split '<|endoftext|>' into '<|', 'endoftext', '|>' due to the regex pattern

    Example: 'a<|endoftext|>b' -> [('a', False), ('<|endoftext|>', True), ('b', False)]

    Args:
        text: Arbitrary Unicode text.
        special_regex: Pattern from :func:`build_special_regex`, or None
            to treat the whole text as ordinary.

    Returns:
        (part, is_special) tuples in text order. Empty ordinary parts are
        dropped.
    """
    if special_regex is None:
        return [(text, False)] if text else []
    ## with a capture group, split() returns [ordinary, special, ordinary, ...]
    ## i.e. the special tokens are exactly at the odd indices
    parts = special_regex.split(text)
    return [(part, ix % 2 == 1) for ix, part in enumerate(parts) if part]


@dataclass(slots=True)
class BPSymbol:
    """One node of the doubly linked list a word is split into.

    Each word is split into BPSymbols. I.e., cat => {'c', 'a', 't'}
    To be able to merge BPSymbols each word is modeled as a linked
    list. I.e., list[BPSymbol]. Thus, we have neighbourship relations.
    For merging, BPSymbol within the list without deliting elements,
    we keep a double linked list overlay over the python list[] type.

    Attributes:
        data: The (byte string) token this symbol currently holds. Grows
            when a merge absorbs the right neighbour.
        prev: Index of the predecessor in the list, -1 for the head.
        next: Index of the successor in the list, -1 for the tail.
        active: False once the symbol was absorbed by a merge into its
            left neighbour.
    """
    data: str
    prev: int = -1
    next: int = -1
    active: bool = True


def build_symbols(chunk: str) -> list[BPSymbol]:
    """Builds the doubly linked BPSymbol list for one chunk.

    Args:
        chunk: A byte string chunk, see :func:`split_to_chunks`.

    Returns:
        One active BPSymbol per character of ``chunk``, linked in order.
    """
    ## build the BPSymbol list as a doubly linked list:
    ## the head has prev = -1, the tail has next = -1
    length = len(chunk)
    return [
        BPSymbol(
            data=chunk[ix],
            prev=ix - 1,
            next=ix + 1 if ix + 1 < length else -1,
            active=True,
        )
        for ix in range(length)
    ]
