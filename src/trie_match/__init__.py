"""
trie-match: A fast trie (prefix tree) for multi-pattern text scanning.

Build a trie from a list of patterns, then scan any text to find all
occurrences in a single pass. Supports case-insensitive matching,
word-boundary detection, overlap resolution, and custom tie-breakers.

Designed for entity detection, content moderation, autocomplete, and
any task that requires matching many patterns against text efficiently.
Serializable for use with PySpark broadcast variables.
"""

from trie_match.trie import Trie, TrieMatch, TrieNode

__all__ = ["Trie", "TrieMatch", "TrieNode"]
__version__ = "0.1.0"
