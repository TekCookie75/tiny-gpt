"""BPETrainer: learns merges from a corpus and returns a BPETokenizer."""
from dataclasses import dataclass, field
from collections import defaultdict
import heapq

from .common import (
    BASE_VOCABULARY,
    BPSymbol,
    build_special_regex,
    build_symbols,
    split_on_special_tokens,
    split_to_chunks,
)
from .special_tokens import DEFAULT_SPECIAL_TOKENS
from .tokenizer import BPETokenizer


@dataclass(slots=True)
class BPEPairInfo:
    """Frequency and positions of one symbol pair during training.

    During the training of the tokenizer we will store
    pair_info: dict[tuple[str, str], BPEPairInfo] = {}
    in order to map for each pair (str, str) the frequency
    within the dataset and the positions, i.e., words
    the pair does occur. The 'positions' keys denote offset
    indices inside the unique-words dataset [(word, freq), ...]

    positions maps word index -> number of occurrences of
    the pair in that word. When the count drops to 0 the index is
    deleted, so positions always lists exactly the words that still
    contain the pair.

    Attributes:
        frequency: Total number of occurrences in the dataset, i.e. the
            sum over all words of (occurrences in word * word frequency).
        positions: Word index -> number of occurrences in that word.
    """
    frequency: int = 0
    positions: dict[int, int] = field(default_factory=dict)


Pair = tuple[str, str]
Heap = list[tuple[int, Pair]]
PairInfo = defaultdict[Pair, BPEPairInfo]


class BPETrainer:
    """Trains a byte level BPE tokenizer.

    Attributes:
        HEAP_COMPACTION_FACTOR: The heap is rebuilt once it holds more than
            this many entries per live pair.
        HEAP_COMPACTION_MIN_SIZE: The heap is never rebuilt below this size.
    """

    ## Lazy deletion leaves stale entries in the heap. Once it is 
    ## HEAP_COMPACTION_FACTOR times larger than the number of live pairs, 
    ## rebuild it from pair_info (O(P)). The minimum size avoids rebuilding 
    ## over and over on tiny corpora.
    HEAP_COMPACTION_FACTOR: int = 4
    HEAP_COMPACTION_MIN_SIZE: int = 100_000

    @staticmethod
    def train(
        text: str | list[str],
        voc_size: int = 50275,
        special_tokens: list[str] | None = None,
    ) -> BPETokenizer:
        """Learns BPE merges from a corpus.

        Args:
            text: The training corpus, either one string or a list of
                strings (e.g. lines or documents). Special token strings in
                it (e.g. '<|endoftext|>' between documents) are cut out
                before counting.
            voc_size: Target *total* vocabulary size: 256 byte tokens + BPE
                merges + special tokens, i.e. the number of rows of the
                model's embedding matrix. Training stops earlier if no pair
                is left to merge.
            special_tokens: Special tokens, appended after the BPE
                vocabulary in this order. None means
                ``special_tokens.DEFAULT_SPECIAL_TOKENS``; [] means none.

        Returns:
            A tokenizer holding the learned merges, vocabulary and special
            tokens.

        Raises:
            ValueError: If special_tokens contains duplicates or empty
                strings, or voc_size leaves no room for the 256 byte tokens.
        """
        if isinstance(text, str):
            text = [text]

        ## special tokens take their ids from the end of the voc_size budget
        if special_tokens is None:
            special_tokens = DEFAULT_SPECIAL_TOKENS
        if len(set(special_tokens)) != len(special_tokens) or '' in special_tokens:
            raise ValueError('special_tokens must be unique, non-empty strings')
        bpe_voc_size = voc_size - len(special_tokens)
        if bpe_voc_size < len(BASE_VOCABULARY):
            raise ValueError(
                f'voc_size must be >= {len(BASE_VOCABULARY) + len(special_tokens)} '
                f'(byte base vocabulary + {len(special_tokens)} special tokens)'
            )
        special_regex = build_special_regex(special_tokens)

        ## analyze frequencies and collect each unique
        ## word as tuple (word: word_frequency)
        ## Words are byte strings (see common.split_to_chunks).
        ## Special tokens are cut out first and not counted at all: they get
        ## their own ids, so BPE must not waste merges on their fragments.
        frequencies: dict[str, int] = {}
        for line in text:
            for part, is_special in split_on_special_tokens(line, special_regex):
                if is_special:
                    continue
                for chunk in split_to_chunks(part):
                    current_freq = frequencies.get(chunk, 0)
                    frequencies[chunk] = current_freq + 1

        ## during merging we need to store for each pair (str,str)
        ## the frequency of occurrence and the actual offsets (position)
        ## within this dataset. This is tracked by the BPEPairInfo dataclass
        pair_info: PairInfo = defaultdict(BPEPairInfo)

        ## keep the unique words from the dataset as list of words, where
        ## each word is a list of BPSymbols.
        ## within the BPSymbols, we keep linked-list type neighbourship.
        ## word_frequencies[i] holds the frequency of words[i], so that a
        ## merge in a word updates neighbour pairs by *that word's* count.
        words: list[list[BPSymbol]] = []
        word_frequencies: list[int] = []

        ## 1. STEP
        ## Pre-fill the pair_info and words data structure
        ## words is the database word ground truth
        ## pair_info becomes the ground truth with respect to frequencies
        for word_index, (raw_word, frequency) in enumerate(frequencies.items()):
            ## generate the pairs as series (i0,i1), (i1,i2), (i2,i3), ...
            for ix in range(len(raw_word) - 1):
                first: str = raw_word[ix]
                second: str = raw_word[ix + 1]
                pair = (first, second)

                # single lookup; creates BPEPairInfo() lazily if new
                BPETrainer._add_occurrence(pair, word_index, frequency, pair_info)

            ## build the BPSymbol list as a doubly linked list (common.build_symbols)
            words.append(build_symbols(raw_word))
            word_frequencies.append(frequency)

        ## 2. STEP
        ## pair_info now holds all relevant data; we need to sequentially
        ## merge the pairs and update the frequencies.
        ## to keep track on the frequencies, we use a binary heap.
        ## the heap is only a hint: it cannot re-sort on updates, so we
        ## leave stale entries in and push fresh ones on top (lazy deletion).
        ## pair_info stays the single source of truth for the real frequency.
        heap: Heap = [(-info.frequency, pair) for pair, info in pair_info.items()]
        heapq.heapify(heap)

        ## 3. STEP
        ## Initialize the base vocabulary: the 256 byte tokens. Now correct,
        ## because every symbol in 'words' is a single byte
        ## (see common.to_byte_string).
        vocabulary: list[str] = list(BASE_VOCABULARY)
        ## Defensive guard: in principle two different pairs can spell the same
        ## string, e.g. ('ab', 'c') and ('a', 'bc') -> 'abc'. The original would
        ## then append 'abc' twice (two ids for one token). With left-to-right
        ## merging I could not trigger this in ~75k random corpora, so this is
        ## cheap insurance that keeps the "token strings are unique" invariant
        ## BPETokenizer.__init__ checks, not a fix for an observed bug.
        known_tokens: set[str] = set(vocabulary)
        merges: list[Pair] = []

        ## 4. STEP
        ## Main merging / training loop
        ## - take highest frequency element (a,b) from heap
        ## - drop it if it is a stale heap entry (frequency no longer matches)
        ## - lookup the (a,b) pair in pair_info to get the BPEPairInfo structure
        ## - use BPEPairInfo::positions to find each word with (a,b) occurrence
        ## - use the word list, i.e., list[BPSymbol], to merge (a,b); this
        ##   destroys (prev,a) and (b,next) and gives birth to (prev,ab) and (ab,next)
        ## - thereby use frequencies to update the pairs in pair_info
        ## - while doing so, push the modified pairs to the heap
        ##   (reason: heap does not re-sort on element updates. so we invalidate
        ##    old data and just push new items)
        while heap and len(vocabulary) < bpe_voc_size:
            neg_frequency, pair = heapq.heappop(heap)
            merge_candidate = pair_info.get(pair)

            ## lazy-deletion staleness check:
            ## skip ghosts whose recorded frequency no longer matches the truth
            if (merge_candidate is None
                    or merge_candidate.frequency <= 0
                    or merge_candidate.frequency != -neg_frequency):
                continue

            merged_count = 0
            ## list(...) copy: the merge removes entries from this very dict
            for position in list(merge_candidate.positions):
                merged_count += BPETrainer._merge_pair_in_word(
                    pair,                       # actual pair to merge
                    words[position],            # word inside we need to apply the merge
                    word_frequencies[position], # frequency of *this* word
                    position,                   # position of the word in the dataset
                    heap,                       # heap to keep frequency invariant
                    pair_info,                  # pair information structure
                )

            ## only emit a token if a real merge actually happened
            assert merged_count > 0, f'fresh heap entry {pair!r} but no occurrence found'
            assert merge_candidate.frequency == 0 and not merge_candidate.positions, \
                f'pair {pair!r} not fully consumed: {merge_candidate}'

            ## frequency 0 and no positions: the entry is identical to a fresh
            ## defaultdict entry, so drop it (memory) - should the pair ever
            ## re-appear, pair_info[pair] simply recreates it.
            del pair_info[pair]

            ## save the prioritized merge ranks
            merges.append(pair)

            ## add the new merged tuple to the vocabulary
            (a, b) = pair
            merged = a + b
            if merged not in known_tokens:
                known_tokens.add(merged)
                vocabulary.append(merged)

            if len(heap) > max(BPETrainer.HEAP_COMPACTION_MIN_SIZE,
                               BPETrainer.HEAP_COMPACTION_FACTOR * len(pair_info)):
                heap = BPETrainer._compact_heap(pair_info)

        ## 5. STEP
        ## Special tokens get the ids directly after the BPE vocabulary.
        return BPETokenizer(
            merges=merges,
            vocabulary=vocabulary,
            special_tokens={
                token: len(vocabulary) + offset for offset, token in enumerate(special_tokens)
            },
        )

    @staticmethod
    def _add_occurrence(pair: Pair, word_index: int, word_frequency: int,
                        pair_info: PairInfo) -> BPEPairInfo:
        """Records one more occurrence of a pair in a word.

        Args:
            pair: The pair that gained an occurrence.
            word_index: Index of the word the occurrence is in.
            word_frequency: Frequency of that word in the dataset.
            pair_info: The pair information structure to update.

        Returns:
            The updated entry of ``pair`` (created if new).
        """
        entry = pair_info[pair]
        entry.frequency += word_frequency
        entry.positions[word_index] = entry.positions.get(word_index, 0) + 1
        return entry

    @staticmethod
    def _remove_occurrence(pair: Pair, word_index: int, word_frequency: int,
                           pair_info: PairInfo) -> BPEPairInfo:
        """Records that one occurrence of a pair in a word is gone.

        When it was the last occurrence in this word, the word is removed
        from ``positions``.

        Args:
            pair: The pair that lost an occurrence.
            word_index: Index of the word the occurrence was in.
            word_frequency: Frequency of that word in the dataset.
            pair_info: The pair information structure to update.

        Returns:
            The updated entry of ``pair``.

        Raises:
            KeyError: If the pair is not recorded for this word, i.e. the
                bookkeeping is inconsistent.
        """
        entry = pair_info[pair]
        entry.frequency -= word_frequency
        count = entry.positions[word_index] - 1
        if count == 0:
            del entry.positions[word_index]
        else:
            entry.positions[word_index] = count
        return entry

    @staticmethod
    def _compact_heap(pair_info: PairInfo) -> Heap:
        """Drops dead pairs and rebuilds the heap without stale entries.

        The new heap holds exactly one (fresh) entry per live pair. Same
        (-frequency, pair) keys -> same pop order, so the training result
        is unchanged.

        Args:
            pair_info: The pair information structure; pairs with
                frequency <= 0 are deleted from it.

        Returns:
            The rebuilt heap.
        """
        for pair in [pair for pair, info in pair_info.items() if info.frequency <= 0]:
            del pair_info[pair]
        heap: Heap = [(-info.frequency, pair) for pair, info in pair_info.items()]
        heapq.heapify(heap)
        return heap

    @staticmethod
    def _merge_pair_in_word(
        pair: Pair,
        word: list[BPSymbol],
        word_frequency: int,
        word_index: int,
        heap: Heap,
        pair_info: PairInfo,
    ) -> int:
        """Merges every occurrence of a pair inside one word.

        Updates the linked list of the word, the frequencies and positions of
        all destroyed and newly born neighbour pairs, and pushes the changed
        pairs onto the heap.

        Args:
            pair: The pair (first, second) to merge.
            word: The word as linked list of BPSymbols; modified in place.
            word_frequency: Frequency of this word in the dataset.
            word_index: Index of this word in the dataset.
            heap: The (lazy deletion) max-heap of (-frequency, pair).
            pair_info: The pair information structure.

        Returns:
            The number of merges performed in this word.
        """
        ## Let us denote the entries of list[BPSymbol] by [predecessor, first, second, successor]
        ## where our goal is to merge the pair, pair = (first, second).
        (first, second) = pair
        merged_str = first + second
        merged_count = 0

        for first_candidate in word:
            if (first_candidate.data == first
                    and first_candidate.active
                    and first_candidate.next != -1):

                second_candidate = word[first_candidate.next]
                if second_candidate.data == second and second_candidate.active:
                    ## tuple (first, second) found as (first_candidate, second_candidate).
                    ## now find the predecessor and successor.

                    predecessor = None
                    if first_candidate.prev != -1:
                        ## there exists a predecessor of which we need to update
                        ## the frequencies. After merging (first, second), the
                        ## pair (predecessor, first) ceases to exist. Hence we
                        ## decrease the frequency of (predecessor, first) by the
                        ## frequency of *this* word and push the update.
                        predecessor = word[first_candidate.prev]
                        preceding_pair = (predecessor.data, first)

                        entry = BPETrainer._remove_occurrence(preceding_pair, word_index, word_frequency, pair_info)
                        # heap keys are negative frequencies (min-heap as max-heap)
                        heapq.heappush(heap, (-entry.frequency, preceding_pair))

                    successor = None
                    if second_candidate.next != -1:
                        ## there exists a successor of which we need to update
                        ## the frequencies. After merging (first, second), the
                        ## pair (second, successor) ceases to exist. Hence we
                        ## decrease the frequency of (second, successor) by the
                        ## frequency of *this* word and push the update.
                        successor = word[second_candidate.next]
                        succeeding_pair = (second, successor.data)

                        entry = BPETrainer._remove_occurrence(succeeding_pair, word_index, word_frequency, pair_info)
                        heapq.heappush(heap, (-entry.frequency, succeeding_pair))

                    ## this occurrence of (first, second) is consumed by the merge,
                    ## so decrease its own frequency by this word's count as well.
                    ## No heap push: the pair is being merged right now.
                    BPETrainer._remove_occurrence(pair, word_index, word_frequency, pair_info)

                    ## now merge the actual data in the list[BPSymbol] linked list,
                    ## i.e., update data, state and links. This must happen BEFORE
                    ## we create the born pairs, because 'merged_str' does not exist
                    ## as a token, and the successor is not reachable through the
                    ## merged node, until the relink is done.
                    first_candidate.data = merged_str
                    second_candidate.active = False
                    if successor is not None:
                        first_candidate.next = second_candidate.next
                        successor.prev = second_candidate.prev  # index of first_candidate
                    else:
                        first_candidate.next = -1

                    ## finally give birth to the new pairs (predecessor, merged)
                    ## and (merged, successor): increase their frequency by this
                    ## word's count, record the position, and push to the heap.
                    if predecessor is not None:
                        new_preceding_pair = (predecessor.data, merged_str)
                        entry = BPETrainer._add_occurrence(new_preceding_pair, word_index, word_frequency, pair_info)
                        heapq.heappush(heap, (-entry.frequency, new_preceding_pair))

                    if successor is not None:
                        new_succeeding_pair = (merged_str, successor.data)
                        entry = BPETrainer._add_occurrence(new_succeeding_pair, word_index, word_frequency, pair_info)
                        heapq.heappush(heap, (-entry.frequency, new_succeeding_pair))

                    merged_count += 1

        return merged_count
