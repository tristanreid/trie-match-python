"""Tests for the trie-match package."""

import pytest

from trie_match import Trie, TrieMatch


# ── Construction ─────────────────────────────────────────────────────


class TestConstruction:
    def test_from_patterns(self):
        trie = Trie.from_patterns(["cat", "car", "card"])
        assert trie.size == 3

    def test_from_pairs(self):
        trie = Trie.from_pairs([("cat", 1), ("car", 2)])
        assert trie.search("cat") == [1]
        assert trie.search("car") == [2]

    def test_insert_and_search(self):
        trie = Trie()
        trie.insert("hello", "world")
        assert trie.search("hello") == ["world"]
        assert trie.search("hell") == []
        assert trie.search("helloo") == []

    def test_tie_breaker(self):
        trie = Trie(tie_breaker=max)
        trie.insert("key", 5)
        trie.insert("key", 10)
        trie.insert("key", 3)
        assert trie.search("key") == [10]

    def test_case_insensitive(self):
        trie = Trie(case_sensitive=False)
        trie.insert("Python", "lang")
        assert trie.search("python") == ["lang"]
        assert trie.search("PYTHON") == ["lang"]
        assert trie.search("Python") == ["lang"]

    def test_starts_with(self):
        trie = Trie.from_patterns(["hello", "help", "world"])
        assert trie.starts_with("hel") is True
        assert trie.starts_with("hello") is True
        assert trie.starts_with("wor") is True
        assert trie.starts_with("xyz") is False

    def test_empty_trie(self):
        trie = Trie()
        assert trie.size == 0
        assert trie.search("anything") == []
        assert trie.find_all("some text") == []


# ── Text scanning ────────────────────────────────────────────────────


class TestFindAll:
    def test_basic_matching(self):
        trie = Trie.from_patterns(["cat", "car"])
        matches = trie.find_all("the cat and the car")
        assert len(matches) == 2
        assert matches[0].match == "cat"
        assert matches[0].start == 4
        assert matches[0].end == 7
        assert matches[1].match == "car"
        assert matches[1].start == 16
        assert matches[1].end == 19

    def test_word_boundaries(self):
        trie = Trie.from_patterns(["the", "car"])
        # With word boundaries (default): "the" should not match inside "there"
        matches = trie.find_all("there is a car")
        assert len(matches) == 1
        assert matches[0].match == "car"

    def test_no_word_boundaries(self):
        trie = Trie.from_patterns(["the", "car"])
        matches = trie.find_all("there is a car", word_boundaries=False)
        assert len(matches) == 2  # "the" inside "there", plus "car"

    def test_case_insensitive_scanning(self):
        trie = Trie.from_patterns(["python", "java"], case_sensitive=False)
        matches = trie.find_all("I love Python and JAVA")
        assert len(matches) == 2
        assert matches[0].match == "Python"  # original casing preserved
        assert matches[1].match == "JAVA"

    def test_multi_word_patterns(self):
        trie = Trie.from_patterns(["New York", "Los Angeles"])
        matches = trie.find_all("Flight from New York to Los Angeles")
        assert len(matches) == 2
        assert matches[0].match == "New York"
        assert matches[1].match == "Los Angeles"

    def test_overlapping_matches(self):
        trie = Trie.from_patterns(["New", "New York", "New York City"])
        matches = trie.find_all("Welcome to New York City!")
        assert len(matches) == 3
        texts = [m.match for m in matches]
        assert "New" in texts
        assert "New York" in texts
        assert "New York City" in texts

    def test_empty_text(self):
        trie = Trie.from_patterns(["cat"])
        assert trie.find_all("") == []

    def test_no_matches(self):
        trie = Trie.from_patterns(["cat", "dog"])
        assert trie.find_all("the quick brown fox") == []

    def test_values_in_matches(self):
        trie = Trie()
        trie.insert("NYC", {"id": 1, "name": "New York City"})
        trie.insert("LA", {"id": 2, "name": "Los Angeles"})
        matches = trie.find_all("NYC to LA")
        assert matches[0].value == {"id": 1, "name": "New York City"}
        assert matches[1].value == {"id": 2, "name": "Los Angeles"}

    def test_adjacent_matches(self):
        trie = Trie.from_patterns(["ab", "cd"])
        matches = trie.find_all("ab cd")
        assert len(matches) == 2


# ── Overlap resolution ───────────────────────────────────────────────


class TestResolveOverlaps:
    def test_basic_resolution(self):
        trie = Trie.from_patterns(["New", "New York", "New York City"])
        matches = trie.find_all("New York City is great")
        resolved = Trie.resolve_overlaps(matches)
        assert len(resolved) == 1
        assert resolved[0].match == "New York City"

    def test_non_overlapping_kept(self):
        trie = Trie.from_patterns(["New York", "Los Angeles"])
        matches = trie.find_all("New York to Los Angeles")
        resolved = Trie.resolve_overlaps(matches)
        assert len(resolved) == 2

    def test_empty_list(self):
        assert Trie.resolve_overlaps([]) == []


# ── Properties ───────────────────────────────────────────────────────


class TestProperties:
    def test_node_count(self):
        trie = Trie.from_patterns(["cat", "car", "card"])
        # root -> c -> a -> t (+ r -> d) = 6 nodes
        assert trie.node_count == 6

    def test_repr(self):
        trie = Trie.from_patterns(["a", "b", "c"])
        assert "size=3" in repr(trie)
        assert "sensitive" in repr(trie)

    def test_len(self):
        trie = Trie.from_patterns(["a", "b", "c"])
        assert len(trie) == 3


# ── Serialization (pickle) ───────────────────────────────────────────


class TestSerialization:
    def test_pickle_roundtrip(self):
        import pickle

        trie = Trie.from_patterns(["cat", "car", "card"])
        data = pickle.dumps(trie)
        restored = pickle.loads(data)
        assert restored.search("cat") == [True]
        assert restored.search("car") == [True]
        matches = restored.find_all("the cat and the car")
        assert len(matches) == 2

    def test_pickle_with_values(self):
        import pickle

        trie = Trie()
        trie.insert("hello", {"id": 1})
        data = pickle.dumps(trie)
        restored = pickle.loads(data)
        assert restored.search("hello") == [{"id": 1}]
