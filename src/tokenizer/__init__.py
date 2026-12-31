"""Byte level BPE tokenizer with special tokens for chat and reasoning.

Example:
    >>> from bpe import BPETrainer, BPETokenizer
    >>> tokenizer = BPETrainer.train(['some training text'], voc_size=400)
    >>> tokenizer.decode(tokenizer.encode('hello 日本'))
    'hello 日本'
    >>> ids = tokenizer.encode('<|thinking|>hm<|/thinking|>', allowed_special='all')
    >>> ids[0] == tokenizer.special_tokens['<|thinking|>']
    True
"""
from . import special_tokens
from .tokenizer import BPETokenizer
from .trainer import BPETrainer

__all__ = ['BPETokenizer', 'BPETrainer', 'special_tokens']
