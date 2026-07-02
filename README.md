# ideablock-distill-rag

A minimal, offline implementation of the **ingest + distill** data layer
for RAG: convert documents into small structured knowledge units ("idea
blocks") with contextual questions and version metadata, merge
near-duplicates into canonical blocks *before* indexing, and compare the
result against naive fixed-size chunking.

## Why

Naive RAG failures often are not retrieval failures -- they are
*representation* failures. Fixed-size chunks carry no version, authority,
or source metadata, so an outdated draft embeds the same as the approved
revision; retrieval happily mixes both and the LLM answers from stale
text. The fix has to happen pre-retrieval, at the data layer:

1. **Ingest** -- split at natural boundaries (paragraphs -> sentences),
   group 2-3 sentences per block (one idea each), attach a
   contextualized question so query embeddings land closer to blocks,
   and stamp metadata (source, version).
2. **Distill** -- cluster semantically near-duplicate blocks across
   documents and versions and keep one canonical block per cluster (the
   highest version wins). Duplicates and stale statements never reach
   the index, shrinking the corpus and the per-query context.

The bundled demo indexes two versions of a fictional travel policy and
shows: the naive index retrieves stale v1 values (`$500`, `5 business
days`) alongside current ones, while the distilled block index only ever
serves the approved v2 values -- with fewer tokens shipped per query and
a smaller index.

This repo uses TF-IDF similarity and keyword-based questions so it runs
with no API calls; production implementations use purpose-built LLMs for
both stages, but the pipeline shape is the same.

## Code map

| Path | Responsibility |
| --- | --- |
| `pipeline.py` | The library: `ingest` (blocks + metadata), `attach_questions` (contextual Q pairing), `distill` (union-find merge of near-duplicates, version-aware canonical choice), `TfidfIndex` (tiny retrieval index). |
| `demo.py` | Side-by-side comparison: naive fixed-size chunks vs distilled idea blocks over two policy versions; reports index size, tokens/query, stale-content flags. |
| `samples/policy_v1.txt` | Outdated policy version (max $500, 5-day approval). |
| `samples/policy_v2.txt` | Approved revision (max $750, 3-day approval, new international section). |
| `requirements.txt` | numpy, scikit-learn. |

## Architecture

```mermaid
flowchart LR
    D1[document v1] --> PARSE[parser / splitter]
    D2[document v2] --> PARSE
    PARSE --> ING["INGEST:<br/>2-3 sentence idea blocks<br/>+ question + source/version metadata"]
    ING --> DIS["DISTILL:<br/>cluster near-duplicates,<br/>keep highest-version canonical"]
    DIS --> IDX[("block index")]
    Q[user query] --> RET["similarity retrieval"]
    IDX --> RET
    RET --> LLM["LLM context<br/>(current version only, fewer tokens)"]
    PARSE -.->|naive baseline: fixed-size chunks| NIDX[("chunk index")]
    NIDX -.->|"mixes v1 + v2, more tokens"| RET
```

## Run it

```bash
pip install -r requirements.txt
python demo.py
```

Expected output: the naive index flags `STALE v1 content retrieved` on
the reimbursement/approval queries; the block index does not, and ships
roughly 2-3x fewer context tokens per query.

## Upstream project

The ingest/distill two-stage design is modeled on the open-source
[Blockify data-optimization pipeline](https://github.com/iternal-technologies-partners/blockify-agentic-data-optimization),
which uses fine-tuned LLMs to produce "IdeaBlocks" and reports large
corpus-size and accuracy gains; this repo is an intentionally tiny,
dependency-light reconstruction of the concept.
