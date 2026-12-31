"""BPETokenizer: encode / decode / save / load.

The tokenizer knows nothing about training. It is created by
``BPETrainer.train()`` or ``BPETokenizer.load()``.
"""
# lazy annotations: 're.Pattern' is never evaluated at runtime
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Set
from typing import Literal
import json

import regex as re

from .common import (
    BASE_VOCABULARY,
    build_special_regex,
    build_symbols,
    from_byte_string,
    split_on_special_tokens,
    split_to_chunks,
)

## 'all' or an explicit set of special token strings
AllowedSpecial = Literal['all'] | Set[str]


class BPETokenizer:
    """Byte level BPE tokenizer built from a merge list and a vocabulary.

    Attributes:
        merges: The learned merges in priority order (index == rank).
        merge_ranks: Lookup table pair -> rank (lower rank merges first).
        vocabulary: Lookup table BPE token (byte string) -> token id.
        inv_vocabulary: Lookup table token id -> BPE token (byte string).
        special_tokens: Lookup table special token (plain text) -> token id.
        inv_special_tokens: Lookup table token id -> special token.
    """

    def __init__(
        self,
        merges: list[tuple[str, str]],
        vocabulary: list[str],
        special_tokens: dict[str, int] | None = None,
        max_cache_size: int = 100_000,
    ):
        """Initializes the tokenizer and validates its data.

        Args:
            merges: The learned merges in priority order. Lists of two
                strings (as produced by JSON) are accepted as well.
            vocabulary: All BPE tokens; the list index is the token id. Must
                contain the 256 byte tokens and every merge result.
            special_tokens: Special token -> id. Ids must not collide with
                BPE ids. None means no special tokens.
            max_cache_size: Maximum number of chunks kept in the LRU
                encode cache.

        Raises:
            ValueError: If the vocabulary contains duplicates, misses one of
                the 256 byte tokens, or misses the result of a merge; or if
                special tokens are empty, share an id, or collide with a
                BPE id.
        """
        ## JSON has no tuples, so after load() every merge
        ## is a list ['a', 'b']. Lists are unhashable and cannot be dict keys,
        ## so normalize to tuples here, once.
        self.merges: list[tuple[str, str]] = [tuple(merge) for merge in merges]

        ## pair -> rank lookup table.
        ## The rank is the position in the merge list = the priority.
        self.merge_ranks: dict[tuple[str, str], int] = {}
        for rank, pair in enumerate(self.merges):
            self.merge_ranks.setdefault(pair, rank)

        self.vocabulary: dict[str, int] = { tok: i for i, tok in enumerate(vocabulary) }
        self.inv_vocabulary: dict[int, str] = { i: tok for i, tok in enumerate(vocabulary) }

        if len(self.vocabulary) != len(vocabulary):
            raise ValueError('vocabulary contains duplicate tokens')
        missing_bytes = [tok for tok in BASE_VOCABULARY if tok not in self.vocabulary]
        if missing_bytes:
            raise ValueError(f'vocabulary is missing {len(missing_bytes)} of the 256 byte tokens')
        for (first, second) in self.merges:
            if first + second not in self.vocabulary:
                raise ValueError(f'merge result {first + second!r} is not in the vocabulary')

        ## Special tokens live in their own tables, NOT in self.vocabulary:
        ## - vocabulary holds byte strings, special tokens are plain text.
        ## - the same string may legally exist as both: '<|endoftext|>' typed
        ##   by a user is encoded as ordinary BPE tokens, the control symbol
        ##   is one special id. One shared dict could not hold both.
        self.special_tokens: dict[str, int] = dict(special_tokens or {})
        self.inv_special_tokens: dict[int, str] = { i: tok for tok, i in self.special_tokens.items() }
        if len(self.inv_special_tokens) != len(self.special_tokens):
            raise ValueError('two special tokens share the same id')
        for token, token_id in self.special_tokens.items():
            if not token:
                raise ValueError('special tokens must be non-empty')
            if token_id < 0 or token_id in self.inv_vocabulary:
                raise ValueError(f'special token {token!r} has invalid or BPE-colliding id {token_id}')

        ## use bounded LRU cache instead of an unbounded dict.
        ## OrderedDict keeps insertion order; move_to_end() marks "recently
        ## used", popitem(last=False) evicts the least recently used entry.
        self._encode_cache: OrderedDict[str, list[int]] = OrderedDict()
        self._max_cache_size = max_cache_size

        ## compiled special token regex per allowed set (usually just one or two)
        self._special_regex_cache: dict[frozenset[str], re.Pattern | None] = {}

    @property
    def vocab_size(self) -> int:
        """Number of rows the model's embedding matrix needs (max id + 1).

        Returns:
            The size of the id space covering BPE and special tokens.
        """
        return max([*self.inv_vocabulary, *self.inv_special_tokens]) + 1

    @staticmethod
    def load(path: str) -> 'BPETokenizer':
        """Loads a tokenizer previously written by :meth:`save`.

        Args:
            path: Path of the JSON file.

        Returns:
            The loaded tokenizer.

        Raises:
            OSError: If the file cannot be opened.
            json.JSONDecodeError: If the file is not valid JSON.
            KeyError: If 'merges' or 'vocabulary' is missing.
            ValueError: If the stored data is inconsistent (see __init__).
        """
        with open(path, 'r', encoding='utf-8') as f:
            bpe_encoder_data = json.load(f)
        return BPETokenizer(
            merges=bpe_encoder_data['merges'],
            vocabulary=bpe_encoder_data['vocabulary'],
            special_tokens=bpe_encoder_data.get('special_tokens', {}),
        )

    def save(self, path: str) -> None:
        """Writes merges, vocabulary and special tokens to a JSON file.

        Args:
            path: Path of the JSON file; overwritten if it exists.

        Raises:
            OSError: If the file cannot be written.
        """
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({
                'merges': self.merges,
                'vocabulary': [self.inv_vocabulary[i] for i in range(len(self.inv_vocabulary))],
                'special_tokens': self.special_tokens,
            }, f)

    def encode(self, text: str, allowed_special: AllowedSpecial = frozenset()) -> list[int]:
        """Takes a string and encodes it into the list of numerical token ids.

        Args:
            text: Arbitrary Unicode text.
            allowed_special: Special tokens that are mapped to their id when
                they occur in ``text``: 'all' or a set of token strings.
                Default: none, i.e. special token text is encoded as ordinary
                bytes. Only allow them for text *you* formatted (chat
                template, document separators), never for raw user input.

        Returns:
            The token ids.

        Raises:
            ValueError: If allowed_special names an unknown special token.
        """
        return self.encode_to_token_ids(text, allowed_special)

    def encode_to_tokens(self, text: str, allowed_special: AllowedSpecial = frozenset()) -> list[str]:
        """Helper function mainly used for debugging.

        First the text will be tokenized, then for the tokenized text, the
        individual tokens will be looked up and returned. Note: BPE tokens
        are byte strings (one char per UTF-8 byte), e.g. 'é' shows up as
        '\\xc3\\xa9'. For ASCII text they look exactly like before.

        Args:
            text: Arbitrary Unicode text.
            allowed_special: See :meth:`encode`.

        Returns:
            The tokens (byte strings or special tokens) the text is split into.
        """
        return self.decode_to_tokens(self.encode_to_token_ids(text, allowed_special))

    def encode_to_token_ids(self, text: str, allowed_special: AllowedSpecial = frozenset()) -> list[int]:
        """Encodes text into token ids, honouring allowed special tokens.

        First the text is cut at the allowed special tokens; each of them
        becomes its single id. The ordinary parts in between are encoded by
        BPE, see :meth:`encode_ordinary`.

        Args:
            text: Arbitrary Unicode text.
            allowed_special: See :meth:`encode`.

        Returns:
            The token ids.

        Raises:
            ValueError: If allowed_special names an unknown special token.
        """
        special_regex = self._get_special_regex(allowed_special)
        encoded_text: list[int] = []
        for part, is_special in split_on_special_tokens(text, special_regex):
            if is_special:
                encoded_text.append(self.special_tokens[part])
            else:
                encoded_text += self.encode_ordinary(part)
        return encoded_text

    def encode_ordinary(self, text: str) -> list[int]:
        """Encodes text with BPE only; special token text is plain bytes.

        Takes a string, splits it in chunks using a GPT style regular
        expression. The individual chunks are then encoded into their
        specific token ids. Finally all token ids are summarized in a list
        of ids.

        Args:
            text: Arbitrary Unicode text.

        Returns:
            The token ids (never a special token id).
        """
        encoded_text: list[int] = []
        for chunk in split_to_chunks(text):
            ## check cache hit
            cached = self._encode_cache.get(chunk)
            if cached is not None:
                self._encode_cache.move_to_end(chunk)
                encoded_text += cached
                continue

            ## Cache miss - encoding required
            encoded_chunk = self._encode_chunk(chunk)
            encoded_text += encoded_chunk
            self._encode_cache[chunk] = encoded_chunk
            if len(self._encode_cache) > self._max_cache_size:
                self._encode_cache.popitem(last=False)

        return encoded_text

    def _get_special_regex(self, allowed_special: AllowedSpecial) -> re.Pattern | None:
        """Returns the (cached) regex matching the allowed special tokens.

        Args:
            allowed_special: See :meth:`encode`.

        Returns:
            The compiled pattern, or None if no special token is allowed.

        Raises:
            ValueError: If allowed_special names an unknown special token.
        """
        if allowed_special == 'all':
            allowed = frozenset(self.special_tokens)
        else:
            allowed = frozenset(allowed_special)
            unknown = allowed - self.special_tokens.keys()
            if unknown:
                raise ValueError(f'unknown special tokens: {sorted(unknown)}')

        if allowed not in self._special_regex_cache:
            self._special_regex_cache[allowed] = build_special_regex(allowed)
        return self._special_regex_cache[allowed]

    def _encode_chunk(self, chunk: str) -> list[int]:
        """Encodes one chunk into its individual token ids.

        Internal helper function that takes one chunk split by the
        GPT2_SPLIT_PATTERN regular expression (already converted to its
        byte string) and encodes it into its individual token ids.

        Args:
            chunk: One byte string chunk, see ``common.split_to_chunks``.

        Returns:
            The token ids of the chunk.
        """
        ## 1st we need to split the string into adjacent pairs
        ## E.g., the chunk "This" becomes (T,h), (h,i), (i,s)
        chunk_split = build_symbols(chunk)

        ## 2nd. we merge on priority
        ## repeatedly find the adjacent pair with the lowest rank that is
        ## actually present, merge it, repeat until no known pair is left.
        ## Cost: O(n) rounds * O(n) scan, independent of the vocabulary size.
        ##
        ## This yields exactly the same result as walking all merges in
        ## order: a merge only creates pairs containing the new token, and
        ## those were learned later, i.e. have a higher rank.
        while True:
            best_rank: int | None = None
            best_pair: tuple[str, str] | None = None
            for symbol in chunk_split:
                if symbol.active and symbol.next != -1:
                    pair = (symbol.data, chunk_split[symbol.next].data)
                    rank = self.merge_ranks.get(pair)
                    if rank is not None and (best_rank is None or rank < best_rank):
                        best_rank = rank
                        best_pair = pair

            ## no mergeable pair left -> done
            if best_pair is None:
                break

            ## apply this merge to all its occurrences, left to right
            (first, second) = best_pair
            for first_symbol in chunk_split:
                if first_symbol.active and first_symbol.next != -1 and first_symbol.data == first:
                    second_symbol = chunk_split[first_symbol.next]
                    if second_symbol.active and second_symbol.data == second:
                        ## merge matched
                        first_symbol.data += second_symbol.data
                        second_symbol.active = False
                        first_symbol.next = second_symbol.next
                        if second_symbol.next != -1:
                            chunk_split[second_symbol.next].prev = second_symbol.prev

        ## 3rd collect the token ids
        ## - skip inactive
        ## - lookup token id
        return [self.vocabulary[symbol.data] for symbol in chunk_split if symbol.active]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        """Decodes a list of integer token ids and returns the resulting string.

        Args:
            ids: Token ids, e.g. as returned by :meth:`encode`.
            skip_special_tokens: Drop special tokens from the output (the
                text between e.g. thinking tags is kept).

        Returns:
            The decoded text.

        Raises:
            ValueError: If an id is neither a BPE nor a special token id.
        """
        return self.decode_to_text(ids, skip_special_tokens)

    def decode_to_tokens(self, ids: list[int]) -> list[str]:
        """Decodes a list of integer token ids into the list of tokens.

        FIX (functionality): unknown ids raise instead of being dropped.

        Args:
            ids: Token ids.

        Returns:
            The tokens: BPE tokens as byte strings (one char per UTF-8
            byte), special tokens as their plain text.

        Raises:
            ValueError: If an id is neither a BPE nor a special token id.
        """
        tokens: list[str] = []
        for i in ids:
            token = self.inv_vocabulary.get(i)
            if token is None:
                token = self.inv_special_tokens.get(i)
            if token is None:
                raise ValueError(f'unknown token id {i}')
            tokens.append(token)
        return tokens

    def decode_to_text(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        """Decodes a list of integer token ids and returns the resulting string.

        Consecutive BPE tokens are concatenated as byte strings first and
        UTF-8 decoded as a whole, because a multi-byte character may be
        spread over several tokens. Special tokens are plain text and are
        inserted between those runs as they are.

        Args:
            ids: Token ids.
            skip_special_tokens: Drop special tokens from the output.

        Returns:
            The decoded text. Incomplete UTF-8 sequences become U+FFFD.

        Raises:
            ValueError: If an id is neither a BPE nor a special token id.
        """
        parts: list[str] = []
        byte_run: list[str] = []
        for i in ids:
            token = self.inv_vocabulary.get(i)
            if token is not None:
                byte_run.append(token)
                continue

            special = self.inv_special_tokens.get(i)
            if special is None:
                raise ValueError(f'unknown token id {i}')
            ## flush the pending byte run before the special token
            parts.append(from_byte_string(''.join(byte_run)))
            byte_run = []
            if not skip_special_tokens:
                parts.append(special)

        parts.append(from_byte_string(''.join(byte_run)))
        return ''.join(parts)
