"""Local text models. Training examples stay inside the current workspace."""

from collections import Counter, defaultdict
from math import log
import re
from functools import lru_cache
from pathlib import Path
from rag.rag_pipeline.hybrid import tokenize


def classify(examples, text):
    counts = defaultdict(Counter)
    prior = Counter()
    vocab = set()
    for label, sample in examples:
        words = tokenize(sample)
        counts[label].update(words)
        prior[label] += 1
        vocab.update(words)
    if len(prior) < 2:
        return None
    terms = [w for w in tokenize(text) if w in vocab]
    if not terms:
        return None

    def score(label):
        n = sum(counts[label].values()) + len(vocab)
        return log(prior[label]) + sum(log((counts[label][w] + 1) / n) for w in terms)

    return max(prior, key=score)


def entities(text):
    return set(re.findall(r"[\w.+-]+@[\w.-]+\.\w+|\b[A-Z]{2,8}-\d{3,}\b", text, re.I))


def expand(ranked, corpus, k):
    """Follow one passage → shared identifier → passage path per seed."""
    links = defaultdict(list)
    for key, body in corpus.items():
        for value in sorted(entities(body)):
            links[value.casefold()].append(key)
    result = []
    for seed in ranked:
        if seed not in result:
            result.append(seed)
        votes = Counter()
        for entity in sorted(entities(corpus[seed])):
            for neighbor in links[entity.casefold()]:
                if neighbor != seed and neighbor not in result:
                    votes[neighbor] += 1
        if votes:
            result.append(votes.most_common(1)[0][0])
        if len(result) >= k:
            break
    return result[:k]


def clusters(samples, n):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.cluster import KMeans

    if not 1 <= n <= len(samples):
        raise ValueError("Select fewer groups")
    vectorizer = TfidfVectorizer(max_features=5000)
    matrix = vectorizer.fit_transform(samples)
    model = KMeans(n_clusters=n, random_state=7, n_init=5).fit(matrix)
    words = vectorizer.get_feature_names_out()
    return [
        f"{i + 1} · " + ", ".join(words[model.cluster_centers_[i].argsort()[::-1][:4]])
        for i in model.labels_
    ]


@lru_cache(maxsize=1)
def handwriting_model(directory):
    if not directory or not Path(directory).is_dir():
        raise ValueError(
            "Configure TROCR_DIR with a local handwritten TrOCR checkpoint"
        )
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    return (
        TrOCRProcessor.from_pretrained(directory, local_files_only=True),
        VisionEncoderDecoderModel.from_pretrained(
            directory, local_files_only=True, use_safetensors=True
        ).eval(),
    )


def transcribe(image, directory):
    processor, model = handwriting_model(directory)
    pixels = processor(images=image.convert("RGB"), return_tensors="pt").pixel_values
    ids = model.generate(pixels, max_new_tokens=128)
    return processor.batch_decode(ids, skip_special_tokens=True)[0]
