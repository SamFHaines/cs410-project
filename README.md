# CS410-Project

## Project Title
Scientific Evidence Retrieval: Comparing Lexical, Semantic, and Hybrid Retrieval Approaches

## Project Keywords

#information-retrieval, #scientific-literature, #semantic-search, #evidence-retrieval, #hybrid-retrieval #project #proposal

## Project Description

Scientific literature contains a large amount of information that can be difficult to retrieve using traditional keyword-based search. In particular, a scientific claim may use terminology that differs from the terminology used in relevant evidence, making purely lexical retrieval methods less effective. This project will investigate approaches for retrieving scientific evidence relevant to a given claim.

We plan to use the SciFact benchmark (https://github.com/allenai/scifact), which contains scientific claims, scientific abstracts, and expert relevance judgments. We will first establish a classical lexical retrieval baseline and then investigate semantic retrieval approaches using pretrained models. We will also investigate methods for combining or improving these approaches, such as score/rank fusion or reranking. The specific algorithms and models will be selected after evaluating their open-source availability, computational requirements, and suitability for our team and project timeline.

We will evaluate retrieval effectiveness using standard information-retrieval metrics such as nDCG@10, MAP@10, and Recall@10, along with additional metrics where appropriate. We will analyze cases where different retrieval approaches succeed or fail to understand their strengths and limitations. Finally, we will develop a lightweight interactive demonstration that allows users to enter a scientific claim and inspect the retrieved evidence, while keeping the primary evaluation independent and reproducible.

## Setup and preparation

Run from the repository root in your Python environment:

```bash
python3 -m pip install -e .
python3 -m scifact_search.cli prepare
```

Preparation reads the raw SciFact dataset in `data/raw/scifact/`: `corpus.jsonl` and `claims_{train,dev,test}.jsonl`.

## Exported files

Outputs under `data/prepared/scifact/`:

| Path | Format |
|---|---|
| `collection/corpus.jsonl` | One document per row: `id`, `contents` |
| `queries/<split>.jsonl` | One query per row: `id`, exact claim `text` |
| `queries/<split>.tsv` | Query ID and text, separated by a tab; no header |
| `qrels/<split>.tsv` | Query ID, `0`, document ID, relevance `1`; no header |

Queries cover all three splits; qrels cover train/dev only. Document text contains the title and abstract sentences.

Files use numeric ID ordering. Reruns overwrite generated files.

## Python interface

```python
from pathlib import Path
from scifact_search.dataset import SciFactDataset

dataset = SciFactDataset()
prepared = dataset.prepare()  # writes to the output folder

queries = dataset.iter_queries("dev")
qrels = dataset.qrels("dev")
eligible_ids = dataset.evaluation_query_ids("dev")
claim = dataset.claims["dev"]["1"]
```

IDs are strings, and sentence indices are zero-based. `dataset.abstracts` maps abstract IDs to `Abstract` objects, and `dataset.claims[split]` maps claim IDs to `Claim` objects. Mappings are read-only and preserve source-file order. Exported files are sorted numerically.

`PreparedDataset` exposes Paths to the `collection_file`, `query_files` (JSONL), `topic_files` (TSV), `qrels_files`, and `evaluation_query_ids`.

Retrievers implement `Retriever.search(query, top_k=10)`, returning ranked `SearchHit` objects.

## Hybrid retrieval

`HybridRetriever` combines results from a lexical retriever and a dense retriever using reciprocal rank fusion (RRF) or convex combination (CC). Both input retrievers must implement `search(query, top_k=10)` and return ranked `SearchHit` objects using the same document IDs.

```python
from scifact_search.retrieval.hybrid import HybridRetriever

# lexical and dense are already initialized retrievers.
rrf = HybridRetriever(
    lexical,
    dense,
    method="rrf",
    candidate_k=100,
    rrf_k=60.0,
)

cc = HybridRetriever(
    lexical,
    dense,
    method="cc",
    candidate_k=100,
    cc_alpha=0.5,
)

query = "Vitamin D reduces inflammation."
rrf_hits = rrf.search(query, top_k=10)
cc_hits = cc.search(query, top_k=10)

for hit in rrf_hits:
    print(hit.abstract.doc_id, hit.score, hit.abstract.title)
```

The hybrid retriever requests `max(candidate_k, top_k)` results from each input retriever, combines documents with matching IDs, and returns up to `top_k` results. `SearchHit.score` contains the fused score. Results are sorted by descending score, with ties broken by descending document ID as a string.

| Parameter | Default | Meaning |
|---|---|---|
| `method` | `"rrf"` | Fusion method: `"rrf"` or `"cc"` |
| `candidate_k` | `100` | Minimum retrieval depth requested from each input retriever |
| `rrf_k` | `60.0` | Positive rank constant used by RRF |
| `cc_alpha` | `0.5` | Dense-score weight used by CC; the lexical weight is `1 - cc_alpha` |

`candidate_k` and `top_k` must be positive integers. `rrf_k` must be finite and positive, and `cc_alpha` must be finite and between 0 and 1, inclusive. Blank queries return an empty list. The caller remains responsible for initializing and closing the input retrievers.

### Reciprocal rank fusion

RRF uses each document's position in the input result lists, ignoring the original retrieval scores. Ranks start at 1. Each retriever that returns a document contributes:

```text
1 / (rrf_k + rank)
```

The final score is the sum of these contributions. A document returned by only one retriever receives only that retriever's contribution.

### Convex combination

CC first applies min–max normalization separately to each retriever's scores for the current query:

```text
normalized_score = (score - min_score) / (max_score - min_score)
```

It then combines the normalized scores:

```text
cc_score = (1 - cc_alpha) * lexical_score_normalized + cc_alpha * dense_score_normalized
```

A document absent from a retriever's results receives zero contribution from that retriever. An empty result list contributes nothing. If all scores in a list are equal, including a list with only one result, its normalized scores are set to zero.

Normalization uses only the retrieved candidates, so changing `candidate_k` can change both the candidate set and the normalized scores. A missing result is treated as zero for fusion; this does not establish that the document's underlying similarity is zero.

At `cc_alpha=0` or `cc_alpha=1`, documents from the zero-weight retriever remain candidates and may appear in zero-score ties. Use the standalone retrievers when evaluating lexical-only or dense-only baselines.

## Evaluation conventions

SUPPORT and CONTRADICT documents both receive relevance `1`. For each claim, an abstract receives one relevance judgment, regardless of how many evidence sentence sets it contains. (We can change this if we want.)

