"""Score JSONL records containing reference, prediction, relevant and retrieved."""

from math import log2
from statistics import mean
import json
import sys


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row = row, [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
    return row[-1]


def score(record, k=10):
    ref, pred = record["reference"], record["prediction"]
    gold = set(record["relevant"])
    if not ref.split() or not gold or k < 1:
        raise ValueError("Supply nonempty reference and relevant IDs and positive k")
    hits = [
        i for i, x in enumerate(dict.fromkeys(record["retrieved"][:k]), 1) if x in gold
    ]
    return dict(
        cer=distance(ref, pred) / len(ref),
        wer=distance(ref.split(), pred.split()) / len(ref.split()),
        recall=len(hits) / len(gold),
        reciprocal_rank=1 / hits[0] if hits else 0,
        ndcg=sum(1 / log2(i + 1) for i in hits)
        / sum(1 / log2(i + 2) for i in range(min(k, len(gold)))),
    )


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf8") as f:
        rows = [score(json.loads(line)) for line in f if line.strip()]
    if not rows:
        sys.exit("No evaluation records")
    print(json.dumps({key: mean(row[key] for row in rows) for key in rows[0]}))
