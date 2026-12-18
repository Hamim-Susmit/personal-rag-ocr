"""Dependency-free lexical ranking and reciprocal rank fusion."""
from collections import Counter
from math import log
import re


def tokenize(text):
    return re.findall(r"\w+", text.casefold())


def bm25(query, documents, k1=1.5, b=0.75):
    """Return positive-scoring document IDs ranked by BM25."""
    tokens = {key: Counter(tokenize(value)) for key, value in documents.items()}
    if not tokens:
        return []
    lengths = {key: sum(counts.values()) for key, counts in tokens.items()}
    average = sum(lengths.values()) / len(tokens) or 1
    scores = Counter()
    for term in set(tokenize(query)):
        df = sum(term in counts for counts in tokens.values())
        if not df:
            continue
        idf = log(1 + (len(tokens) - df + 0.5) / (df + 0.5))
        for key, counts in tokens.items():
            tf = counts[term]
            if tf:
                scores[key] += idf * tf * (k1 + 1) / (
                    tf + k1 * (1 - b + b * lengths[key] / average)
                )
    return sorted(scores, key=lambda key: (-scores[key], key))


def reciprocal_rank_fusion(*rankings, constant=60):
    if constant <= 0:
        raise ValueError("constant must be positive")
    scores = Counter()
    for ranking in rankings:
        for rank, key in enumerate(dict.fromkeys(ranking), 1):
            scores[key] += 1 / (constant + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
