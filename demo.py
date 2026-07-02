"""Naive chunk RAG vs an ingest+distill idea-block pipeline, side by side.

Scenario: two versions of the same travel policy live in the corpus
(v1 outdated, v2 approved). Two values changed between versions (max
reimbursement $500 -> $750, approval SLA 5 -> 3 business days) and v2
added an international-travel section.

* The NAIVE index chunks both files at a fixed size and retrieves by
  similarity -- so an outdated chunk and the current one look identical
  to the embedding space, and query context can mix versions.
* The BLOCK index ingests both files into 2-3 sentence idea blocks with
  version metadata, then distills near-duplicates keeping the highest
  version. Stale statements never reach the index.

The script reports index sizes, tokens shipped per query, and whether
each retrieval contains stale v1 values.

    python demo.py
"""

from __future__ import annotations

import os

from pipeline import TfidfIndex, attach_questions, distill, ingest

HERE = os.path.dirname(os.path.abspath(__file__))
STALE_MARKERS = ("$500", "5 business days")  # values that only exist in v1

QUERIES = [
    "What is the maximum reimbursement for a business trip?",
    "How long does expense report approval take?",
    "Do I need receipts for expenses?",
    "What is required for international trips?",
]


def load(name: str) -> str:
    with open(os.path.join(HERE, "samples", name), encoding="utf-8") as fh:
        return fh.read()


def fixed_chunks(text: str, source: str, size: int = 350) -> list:
    return [f"[{source}] {text[i:i + size].strip()}"
            for i in range(0, len(text), size)]


def n_tokens(text: str) -> int:
    return len(text.split())


def main() -> None:
    v1, v2 = load("policy_v1.txt"), load("policy_v2.txt")

    # ---- naive pipeline ------------------------------------------------
    naive_units = fixed_chunks(v1, "policy_v1") + fixed_chunks(v2, "policy_v2")
    naive_index = TfidfIndex(naive_units)

    # ---- ingest + distill pipeline --------------------------------------
    blocks = ingest(v1, "policy_v1", version=1) + ingest(v2, "policy_v2",
                                                         version=2)
    attach_questions(blocks)
    canonical = distill(blocks)
    block_units = [f"[{b.source} v{b.version}] {b.question} {b.text}"
                   for b in canonical]
    block_index = TfidfIndex(block_units)

    print("corpus: policy_v1 (outdated) + policy_v2 (approved)")
    print(f"  naive units : {len(naive_units)} fixed-size chunks, "
          f"{sum(n_tokens(u) for u in naive_units)} tokens indexed")
    print(f"  idea blocks : {len(blocks)} ingested -> {len(canonical)} after "
          f"distill ({sum(n_tokens(u) for u in block_units)} tokens indexed)")
    merged = [b for b in canonical if b.merged_from > 1]
    print(f"  distill merged {len(merged)} duplicate cluster(s); canonical "
          f"blocks keep the highest version present in each cluster")
    print()

    total = {"naive": 0, "blocks": 0}
    for query in QUERIES:
        print(f"Q: {query}")
        for label, index in (("naive", naive_index), ("blocks", block_index)):
            hits = index.search(query, k=3)
            context = "\n".join(text for _, text in hits)
            tokens = n_tokens(context)
            total[label] += tokens
            stale = [m for m in STALE_MARKERS if m in context]
            flag = f"  STALE v1 content retrieved: {stale}" if stale else ""
            print(f"  {label:<7} top-3 context: {tokens:>4} tokens{flag}")
            print(f"          best hit: {hits[0][1][:90]}...")
        print()

    print(f"tokens shipped to the LLM across {len(QUERIES)} queries: "
          f"naive {total['naive']} vs blocks {total['blocks']} "
          f"({total['naive'] / max(total['blocks'], 1):.1f}x reduction)")


if __name__ == "__main__":
    main()
