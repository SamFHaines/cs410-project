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

## Evaluation conventions

SUPPORT and CONTRADICT documents both receive relevance `1`. For each claim, an abstract receives one relevance judgment, regardless of how many evidence sentence sets it contains. (We can change this if we want.)

