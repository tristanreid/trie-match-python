"""
Core trie data structure for multi-pattern text scanning.

Usage:

    from trie_match import Trie

    # Simple pattern matching (no values)
    trie = Trie.from_patterns(["New York", "Los Angeles", "San Francisco"])
    matches = trie.find_all("Flight from New York to Los Angeles")
    # [TrieMatch(value=True, match='New York', start=12, end=20),
    #  TrieMatch(value=True, match='Los Angeles', start=24, end=35)]

    # With associated values
    trie = Trie()
    trie.insert("New York", {"id": 1, "type": "city"})
    trie.insert("New Orleans", {"id": 2, "type": "city"})
    matches = trie.find_all("New York and New Orleans")

    # Case-insensitive matching
    trie = Trie(case_sensitive=False)
    trie.insert("python", "lang")
    trie.find_all("I love Python")  # matches "Python"

    # PySpark broadcast
    broadcast_trie = spark.sparkContext.broadcast(trie)
    df.withColumn("entities", find_entities_udf(col("text")))
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Generic, List, Optional, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class TrieMatch(Generic[T]):
    """A match found by scanning text against a trie.

    Attributes:
        value: The value associated with the matched pattern.
        match: The matched text as it appeared in the input (original casing).
        start: Start index in the input text (inclusive).
        end: End index in the input text (exclusive).
    """

    value: T
    match: str
    start: int
    end: int

    @property
    def pattern(self) -> str:
        """The matched text (alias for match)."""
        return self.match

    def __len__(self) -> int:
        return self.end - self.start


class TrieNode(Generic[T]):
    """A node in the trie. Each node has optional values and a map of children."""

    __slots__ = ("values", "children")

    def __init__(self) -> None:
        self.values: List[T] = []
        self.children: Dict[str, TrieNode[T]] = {}

    @property
    def is_terminal(self) -> bool:
        """Whether any pattern terminates at this node."""
        return len(self.values) > 0


class Trie(Generic[T]):
    """A generic trie (prefix tree) for multi-pattern text scanning.

    Type parameter T is the type of values associated with each pattern.
    Use ``Trie.from_patterns()`` for simple pattern lists (values default
    to ``True``).

    Args:
        case_sensitive: If False, patterns and text are lowercased before
            matching. Default True.
        tie_breaker: Optional function ``(existing, new) -> winner`` called
            when inserting a pattern that already exists. By default, the
            new value is appended (both are kept).
    """

    def __init__(
        self,
        case_sensitive: bool = True,
        tie_breaker: Optional[Callable[[T, T], T]] = None,
    ) -> None:
        self.root: TrieNode[T] = TrieNode()
        self.case_sensitive = case_sensitive
        self.tie_breaker = tie_breaker
        self._size = 0

    # ── Construction ─────────────────────────────────────────────────

    def insert(self, pattern: str, value: T = True) -> None:  # type: ignore[assignment]
        """Insert a pattern with an associated value.

        If ``tie_breaker`` was provided and the pattern already exists,
        the tie-breaker resolves the conflict. Otherwise both values are
        kept (the node accumulates a list).

        Args:
            pattern: The string pattern to insert.
            value: Value to associate with this pattern.
        """
        node = self.root
        normalized = self._normalize(pattern)

        for char in normalized:
            if char not in node.children:
                node.children[char] = TrieNode()
            node = node.children[char]

        if self.tie_breaker is not None and node.values:
            node.values = [self.tie_breaker(node.values[0], value)]
        else:
            node.values.append(value)
        self._size += 1

    @classmethod
    def from_patterns(
        cls,
        patterns: List[str],
        case_sensitive: bool = True,
    ) -> "Trie[bool]":
        """Create a trie from a simple list of patterns.

        Each pattern is associated with the value ``True``. Use this when
        you only need to know *whether* a pattern matched, not *which value*
        it maps to.

        Args:
            patterns: List of string patterns.
            case_sensitive: If False, matching is case-insensitive.

        Returns:
            A new Trie with all patterns inserted.
        """
        trie: Trie[bool] = cls(case_sensitive=case_sensitive)
        for p in patterns:
            trie.insert(p, True)
        return trie

    @classmethod
    def from_pairs(
        cls,
        pairs: List[tuple],
        case_sensitive: bool = True,
        tie_breaker: Optional[Callable] = None,
    ) -> "Trie":
        """Create a trie from (pattern, value) pairs.

        Args:
            pairs: List of (pattern, value) tuples.
            case_sensitive: If False, matching is case-insensitive.
            tie_breaker: Optional conflict resolution function.

        Returns:
            A new Trie with all patterns inserted.
        """
        trie = cls(case_sensitive=case_sensitive, tie_breaker=tie_breaker)
        for pattern, value in pairs:
            trie.insert(pattern, value)
        return trie

    # ── Lookup ───────────────────────────────────────────────────────

    def search(self, word: str) -> List[T]:
        """Look up an exact word. Returns list of values, or empty list."""
        node = self.root
        normalized = self._normalize(word)
        for char in normalized:
            if char not in node.children:
                return []
            node = node.children[char]
        return list(node.values)

    def starts_with(self, prefix: str) -> bool:
        """Check if any pattern starts with the given prefix."""
        node = self.root
        normalized = self._normalize(prefix)
        for char in normalized:
            if char not in node.children:
                return False
            node = node.children[char]
        return True

    # ── Text scanning ────────────────────────────────────────────────

    def find_all(
        self,
        text: str,
        word_boundaries: bool = True,
    ) -> List[TrieMatch[T]]:
        """Find all pattern matches in the given text.

        For each starting position in the text, walks the trie as far as
        possible, emitting a match at every terminal node encountered.

        Args:
            text: The text to scan.
            word_boundaries: If True (default), only match patterns that
                are flanked by non-alphanumeric characters (or string
                start/end). Set to False for substring matching.

        Returns:
            List of TrieMatch objects, in order of occurrence. May contain
            overlapping matches; use ``resolve_overlaps()`` to keep only
            the longest non-overlapping matches.
        """
        if not text:
            return []

        normalized = self._normalize(text)
        matches: List[TrieMatch[T]] = []

        for i in range(len(normalized)):
            node = self.root
            j = i

            while j < len(normalized) and normalized[j] in node.children:
                node = node.children[normalized[j]]

                if node.is_terminal:
                    if word_boundaries:
                        at_start = i == 0 or not text[i - 1].isalnum()
                        at_end = j + 1 == len(text) or not text[j + 1].isalnum()
                        if at_start and at_end:
                            for value in node.values:
                                matches.append(
                                    TrieMatch(
                                        value=value,
                                        match=text[i : j + 1],
                                        start=i,
                                        end=j + 1,
                                    )
                                )
                    else:
                        for value in node.values:
                            matches.append(
                                TrieMatch(
                                    value=value,
                                    match=text[i : j + 1],
                                    start=i,
                                    end=j + 1,
                                )
                            )
                j += 1

        return matches

    # ── Overlap resolution ───────────────────────────────────────────

    @staticmethod
    def resolve_overlaps(matches: List[TrieMatch[T]]) -> List[TrieMatch[T]]:
        """Keep only the longest non-overlapping matches.

        When matches overlap, keeps the longest match at each position.
        Ties are broken by start position (earlier wins).

        Args:
            matches: List of TrieMatch objects (from find_all).

        Returns:
            Filtered list with no overlapping matches.
        """
        if not matches:
            return []

        sorted_matches = sorted(
            matches, key=lambda m: (m.start, -(m.end - m.start))
        )

        result = [sorted_matches[0]]
        for m in sorted_matches[1:]:
            prev = result[-1]
            if m.start >= prev.end:
                result.append(m)
        return result

    # ── Properties ───────────────────────────────────────────────────

    @property
    def size(self) -> int:
        """Number of insertions (including duplicates)."""
        return self._size

    @property
    def node_count(self) -> int:
        """Total number of nodes in the trie (including root)."""
        count = 0

        def walk(node: TrieNode) -> None:
            nonlocal count
            count += 1
            for child in node.children.values():
                walk(child)

        walk(self.root)
        return count

    # ── Internal ─────────────────────────────────────────────────────

    def _normalize(self, text: str) -> str:
        return text if self.case_sensitive else text.lower()

    def __len__(self) -> int:
        return self._size

    def __repr__(self) -> str:
        cs = "sensitive" if self.case_sensitive else "insensitive"
        return f"Trie(size={self._size}, case_{cs})"
