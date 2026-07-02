"""A minimal ingest + distill preprocessing pipeline for RAG.

Instead of slicing documents into fixed-size chunks, the pipeline sits
between the parser and the vector index and produces small structured
knowledge units ("idea blocks"):

* INGEST  -- split at natural boundaries (paragraphs, then sentences),
  group 2-3 sentences per block, attach a contextualized question (so
  query embeddings land nearer the block) and metadata (source, version).
* DISTILL -- cluster near-duplicate blocks across documents/versions and
  merge each cluster into one canonical block, keeping the *highest
  version*. This is what stops retrieval from mixing an outdated draft
  with the approved revision: the representation is fixed before
  retrieval ever runs.

Everything here is deliberately heuristic (TF-IDF similarity, keyword
questions) so it runs offline; production systems use purpose-built LLMs
for both stages, but the pipeline shape is identical.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_STOP = {"the", "a", "an", "and", "or", "of", "to", "in", "for", "is",
         "are", "with", "on", "by", "be", "will", "must", "may", "that",
         "this", "all", "any", "per", "each", "within", "from", "as"}


@dataclass
class IdeaBlock:
    text: str
    source: str
    version: int
    question: str = ""
    merged_from: int = 1
    merged_sources: list = field(default_factory=list)


# ------------------------------------------------------------- ingest

def _sentences(paragraph: str) -> list:
    parts = re.split(r"(?<=[.!?])\s+", paragraph.strip())
    return [p.strip() for p in parts if p.strip()]


def _group(sentences: list, max_size: int = 3) -> list:
    """Group sentences into runs of 2-3 (avoid a dangling single)."""
    groups, i, n = [], 0, len(sentences)
    while i < n:
        remaining = n - i
        size = 2 if remaining == 4 else min(max_size, remaining)
        groups.append(sentences[i:i + size])
        i += size
    return groups


def ingest(text: str, source: str, version: int) -> list:
    """Document text -> list of IdeaBlocks (no questions yet)."""
    blocks = []
    for paragraph in re.split(r"\n\s*\n", text):
        if not paragraph.strip():
            continue
        for group in _group(_sentences(paragraph)):
            blocks.append(IdeaBlock(" ".join(group), source, version,
                                    merged_sources=[source]))
    return blocks


def attach_questions(blocks: list) -> None:
    """Give every block a contextualized question built from its most
    distinctive terms (a stand-in for LLM-generated Q/A pairing)."""
    vec = TfidfVectorizer(stop_words=list(_STOP))
    X = vec.fit_transform([b.text for b in blocks])
    vocab = np.array(vec.get_feature_names_out())
    for block, row in zip(blocks, X.toarray()):
        top = vocab[np.argsort(row)[::-1][:2]]
        block.question = (f"What does the policy state about "
                          f"{' and '.join(t for t in top if t)}?")


# ------------------------------------------------------------ distill

def distill(blocks: list, threshold: float = 0.75) -> list:
    """Merge near-duplicate blocks; each cluster keeps one canonical
    block -- the highest-version (then longest) member."""
    if not blocks:
        return []
    vec = TfidfVectorizer(stop_words=list(_STOP))
    X = vec.fit_transform([b.text for b in blocks])
    sim = cosine_similarity(X)

    parent = list(range(len(blocks)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(blocks)):
        for j in range(i + 1, len(blocks)):
            if sim[i, j] >= threshold:
                parent[find(i)] = find(j)

    clusters: dict = {}
    for idx in range(len(blocks)):
        clusters.setdefault(find(idx), []).append(blocks[idx])

    canonical = []
    for members in clusters.values():
        best = max(members, key=lambda b: (b.version, len(b.text)))
        keep = IdeaBlock(best.text, best.source, best.version,
                         question=best.question,
                         merged_from=len(members),
                         merged_sources=sorted({m.source for m in members}))
        canonical.append(keep)
    return canonical


# ---------------------------------------------------------- retrieval

class TfidfIndex:
    """Tiny TF-IDF retrieval index over arbitrary text units."""

    def __init__(self, texts: list):
        self.texts = texts
        self.vec = TfidfVectorizer(stop_words=list(_STOP))
        self.X = self.vec.fit_transform(texts)

    def search(self, query: str, k: int = 3) -> list:
        q = self.vec.transform([query])
        scores = cosine_similarity(q, self.X)[0]
        order = np.argsort(scores)[::-1][:k]
        return [(float(scores[i]), self.texts[i]) for i in order]
