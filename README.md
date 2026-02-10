# trie-match

A fast, generic trie (prefix tree) for multi-pattern text scanning in Python.

Build a dictionary of patterns once, then scan any text to find all occurrences in a single pass. `O(N × L)` where N is text length and L is max pattern length — independent of the number of patterns.

## Installation

```bash
pip install trie-match
```

## Quick Start

```python
from trie_match import Trie

# Simple pattern matching
trie = Trie.from_patterns(["New York", "Los Angeles", "San Francisco"])
matches = trie.find_all("Flight from New York to Los Angeles")

for m in matches:
    print(f"  '{m.match}' at [{m.start}:{m.end}]")
# 'New York' at [12:20]
# 'Los Angeles' at [24:35]
```

## Features

### Associate values with patterns

```python
trie = Trie()
trie.insert("NYC", {"id": 1, "type": "city"})
trie.insert("LAX", {"id": 2, "type": "airport"})

matches = trie.find_all("Fly from NYC to LAX")
print(matches[0].value)  # {"id": 1, "type": "city"}
```

### Case-insensitive matching

```python
trie = Trie.from_patterns(["python", "java"], case_sensitive=False)
matches = trie.find_all("I love Python and JAVA")
print(matches[0].match)  # "Python" (original casing preserved)
```

### Word boundary detection

By default, patterns only match at word boundaries:

```python
trie = Trie.from_patterns(["the", "car"])
trie.find_all("there is a car")       # ["car"] — "the" not matched inside "there"
trie.find_all("there is a car",
              word_boundaries=False)   # ["the", "car"]
```

### Overlap resolution

When patterns overlap (e.g., "New York" and "New York City"), keep only the longest non-overlapping matches:

```python
trie = Trie.from_patterns(["New", "New York", "New York City"])
matches = trie.find_all("Welcome to New York City!")

# All 3 matches found
print(len(matches))  # 3

# Keep only the longest
resolved = Trie.resolve_overlaps(matches)
print(resolved[0].match)  # "New York City"
```

### Tie-breakers for duplicate patterns

When the same pattern maps to multiple values, use a tie-breaker:

```python
trie = Trie(tie_breaker=max)
trie.insert("Python", 0.8)
trie.insert("Python", 0.95)
print(trie.search("Python"))  # [0.95]
```

## Use with PySpark

The `Trie` is pickle-serializable, making it ideal for Spark broadcast variables:

```python
from pyspark.sql import SparkSession
from pyspark.sql.functions import udf, col
from pyspark.sql.types import ArrayType, StringType
from trie_match import Trie

spark = SparkSession.builder.getOrCreate()

# Build trie from entity catalog
entities = [("New York", "city"), ("Python", "language"), ...]
trie = Trie.from_pairs(entities, case_sensitive=False)

# Broadcast to all executors
broadcast_trie = spark.sparkContext.broadcast(trie)

# Use in UDF
@udf(ArrayType(StringType()))
def find_entities(text):
    if not text:
        return []
    matches = broadcast_trie.value.find_all(text)
    resolved = Trie.resolve_overlaps(matches)
    return [m.match for m in resolved]

df = df.withColumn("entities", find_entities(col("text")))
```

## API Reference

### `Trie(case_sensitive=True, tie_breaker=None)`

Create an empty trie.

### `Trie.from_patterns(patterns, case_sensitive=True)`

Create a trie from a list of strings (values default to `True`).

### `Trie.from_pairs(pairs, case_sensitive=True, tie_breaker=None)`

Create a trie from `(pattern, value)` tuples.

### `trie.insert(pattern, value=True)`

Insert a pattern with an associated value.

### `trie.search(word) -> List[T]`

Exact lookup. Returns list of values, or empty list.

### `trie.starts_with(prefix) -> bool`

Check if any pattern starts with the given prefix.

### `trie.find_all(text, word_boundaries=True) -> List[TrieMatch]`

Find all matches in text. Each `TrieMatch` has `.value`, `.match`, `.start`, `.end`.

### `Trie.resolve_overlaps(matches) -> List[TrieMatch]`

Keep only the longest non-overlapping matches.

### `trie.size` / `len(trie)`

Number of inserted patterns.

### `trie.node_count`

Total nodes in the trie (shows prefix compression).

## Performance

| Patterns | Trie Nodes | Build Time | Scan Time (per doc) |
|----------|-----------|------------|---------------------|
| 1,000    | ~8,000    | ~5ms       | <1ms                |
| 10,000   | ~60,000   | ~30ms      | <1ms                |
| 100,000  | ~400,000  | ~200ms     | ~1ms                |

Scan time is `O(N × L)` — independent of the number of patterns.

## License

MIT
