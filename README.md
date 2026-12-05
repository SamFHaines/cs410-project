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

## Dense retrieval

Run `prepare` first. Model names are the keys of `ENCODER_CONFIGS` in `retrieval/encoders.py`: `minilm`, `bge-small`, `bge-base`, `e5-base`, `pubmedbert`.

```bash
python3 -m scifact_search.cli index-dense --model bge-base            # embed the corpus (once per model)
python3 -m scifact_search.cli search-dense --model bge-base --query "..."
python3 -m scifact_search.cli run-dense --model bge-base --split dev  # writes runs/dense-bge-base-dev.trec
```

- **Index:** `indexes/dense/<model>/` holds `embeddings.npy`, `doc_ids.json` (row to doc ID) and `dense-index.json`. The index is rebuilt automatically when the model settings (model ID, max length, prefixes, normalization) or the document text change. `--force` rebuilds it unconditionally.
- **Text:** documents are the `contents` field of the prepared corpus, the same text BM25 indexes. Query and document prefixes come from the model's config and are always passed explicitly.
- **Scores:** a dot product, which is cosine similarity for every model except `pubmedbert` (trained for raw dot product). Ties are broken by doc ID descending, the same as `trec_eval`.
- **Run files:** TREC format (`qid Q0 docid rank score tag`), top 100 per claim by default, for every claim in the split. `<run>.trec.json` records the model settings, device and library versions. `runs/` is not committed.
- **Reproducibility:** the device is chosen automatically (CUDA, then Apple Silicon, then CPU). Different devices give slightly different scores, so for numbers we report, build the index with `index-dense --model <m> --device cpu --force` and pass `--device cpu` to `run-dense`. The device is recorded but is not part of the fingerprint, so changing it alone does not trigger a rebuild. Model weights are not pinned to a Hugging Face revision either; if a model is updated upstream, rebuild with `--force`.

From Python, for example in the hybrid method:

```python
from scifact_search.dataset import SciFactDataset
from scifact_search.retrieval.dense import open_dense_retriever

dataset = SciFactDataset()
with open_dense_retriever("data/prepared/scifact/collection/corpus.jsonl", "indexes/dense",
                          dataset.abstracts, "bge-base") as retriever:
    hits = retriever.batch_search(["claim one", "claim two"], top_k=100)
    scores = retriever.score_documents("claim one", ["4983", "13734012"])
```

Tests: `python3 -m pytest` runs the fast suite; `python3 -m pytest -m slow` runs the real-model test.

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

## Evaluating run files

```bash
python3 -m scifact_search.cli run-bm25 --split dev --k1 1.5 --b 0.5   # writes runs/bm25-dev.trec
python3 -m scifact_search.cli evaluate --split dev --runs runs/bm25-dev.trec runs/dense-bge-base-dev.trec
```

`evaluate` scores each run with `ir_measures` on nDCG@10, AP@10 (MAP@10 when averaged), R@10, P@10 and R@100, over the judged claims only (188 on dev, 505 on train). A judged claim missing from a run scores 0. It writes `results/metrics_<split>.csv` (one row per run) and `results/per_claim_<split>.csv` (one row per claim and run, joinable to the claim-type labels on `claim_id`). R@100 needs at least 100 results per claim, so `evaluate` warns when a run is shallower. Most claims have one relevant abstract, so P@10 is at most about 0.1.

BM25's `k1=1.5, b=0.5` and the `bge-base` model were chosen on train in `src/optimizer.ipynb`; report dev numbers from those settings only.

## Long abstracts and prefix ablations

`run-dense-split` scores each abstract by its best passage, where a passage is the title plus a group of `--window` consecutive sentences. `--mode long` splits only the abstracts the model would truncate. `--mode long-head` is a control that splits only the part of those abstracts the model already sees. `--mode all` splits every abstract. Passage embeddings are saved under `indexes/dense-passages/<model>/`, and the run's `.json` file records which abstracts are truncated and where.

```bash
python3 -m scifact_search.cli run-dense-split --model bge-base --split dev --mode long --window 3
python3 -m scifact_search.cli compare-long-abstracts --split dev --baseline runs/dense-bge-base-dev.trec \
  --runs runs/dense-bge-base-long-w3-dev.trec
```

`compare-long-abstracts` compares per-claim nDCG@10 with a baseline run on subsets of claims, for example claims whose evidence lies past the cut. It reports wins, ties and losses, and an exact sign test.

The ablation models `bge-base-noprefix`, `e5-base-noprefix` and `e5-base-noqueryprefix` drop the models' query and passage prefixes. They work with `run-dense` but are not candidates for the main comparison.

`sample-claim-labels` draws a stratified sample of claims for checking the claim-type labels by hand.

Results and reproduction commands: `docs/long-abstracts-and-label-check.md`.

## Claim-type labels

For failure analysis, each evaluable claim (one with at least one relevant abstract) is labelled by type, so per-claim scores from any method can be compared by claim type.

```bash
python3 -m scifact_search.cli label-claims --split dev   # writes results/claim_types_dev.csv
```

The CSV has one row per claim, sorted by numeric ID. Join it to per-claim scores on `claim_id`, and read it with `pd.read_csv(path, dtype={"claim_id": str})` so the IDs match the string query IDs used by `ir_measures`. A `.json` file next to it records the medians and the rare-term threshold. `results/` is not committed; rerun the command after changing any rule.

| Column | Rule |
|---|---|
| `word_overlap` | Fraction of the claim's content words found in the title + abstract of its best-matching relevant abstract, rounded to 4 decimals. Content words are lowercased alphanumeric tokens (Greek letters included), minus stopwords and single letters |
| `low_overlap` | `word_overlap` is at or below the split's median |
| `has_negation` | Contains `not`, `no`, `never`, `neither`, `nor`, `none`, `without`, `cannot` or `n't`, in lowercase or with a leading capital (so "NO", nitric oxide, does not count) |
| `has_number` | A figure: a token starting with a digit (`10%`, `400mg`, `1,000`, `1/2000`) or a spelled-out quantity (`six`, `ten`, `million`, `twice`, `2-fold`). Not digits inside names (`APOE4`, `IL-6`, `Arp2/3`), chemical positions (`3-kinase`) or `type 1` |
| `has_acronym_or_symbol` | A token has two or more capitals (`DNA`, `mRNA`, `CRP`), a letter followed by a digit (`BRCA1`, `IL-6`, `p53`) or a Greek letter (`TNF-α`) |
| `has_rare_term` | A content word of 4+ letters appears in 1 to 5 corpus abstracts. This catches drug, chemical and organism names without capitals or digits (`varenicline`, `clostridium`) |
| `has_specialized_name` | `has_acronym_or_symbol` or `has_rare_term` |
| `claim_length` / `length_bucket` | Word count; `short` if at or below the split's median, otherwise `long` |
| `label` | `SUPPORT` or `CONTRADICT` from the answer key (no claim mixes both) |
| `num_relevant` | Number of relevant abstracts |

The rules are heuristics, and spot checks of dev show these known errors:
- **Numbers:** the main remaining false positive is a name followed by a separate digit (`MEK 1/2`, `BRCA 1`, `T helper 2`, `Ptdlns(3,4)P 2`), plus "two component systems". Figures directly inside parentheses, such as `(10%)`, are not counted.
- **Acronyms and symbols:** Roman numerals (`type II`) and country codes (`UK`) are included.
- **Rare terms:** about a third of dev flags are ordinary but rare words or inflections (`cleave`, `strata`, `repairs`, `uninvolved`), and names that appear in no abstract at all (`tirasemtiv`) are not flagged. Because of that noise, `has_specialized_name` covers two-thirds of dev claims, so prefer the two component columns when comparing methods.
- **Negation:** negation built into a word (`unrelated`, `incapable`) is missed.
- **Overlap:** exact words without stemming, so "reduce" does not match "reduces".

Counts on dev (188 claims) are: 98 low overlap, 17 negation, 17 numbers, 97 acronyms or symbols, 65 rare terms, 126 specialized names, 101 short and 64 contradict.

## Frontend UI

The project includes a web interface for interactively comparing the different scientific evidence retrieval methods. The UI is served by the FastAPI backend and allows users to search for scientific claims and inspect the retrieved abstracts.

## UI Features
- Retrieval method selection: Switch between BM25, Query Likelihood (QLD), Dense Retrieval, and Hybrid Retrieval.

- Search: Enter a scientific claim to retrieve relevant abstracts from the SciFact corpus.

- Search results: View ranked abstracts, including their titles, content, retrieval scores, and other result information.

- Performance Overview: Compare retrieval methods using standard information-retrieval metrics on selected SciFact development-set claims. The displayed metrics include nDCG@10, AP@10, P@10, R@10, and R@100.

## Starting The UI

The frontend is served by the FastAPI backend. You don't need a separate frontend development server or Node.js installation to run the UI.

1. Set up your Python enviorment

Use your preferred Python enviorment manager(system Python, venv, Conda, or another enviroment manager). Python dependencies can be installed using the projects requirements.txt

```bash
python -m pip install -r requirements.txt
```

2. Prepare the SciFact Dataset

if the dataset has not already been prepared, run:

```bash
python -m scifact_search.cli prepare
```

3. Start the backend server

From the project root, run:

```bash
PYTHONPATH=src uvicorn scifact_search.api:app --reload
```

4. Open the UI

Once the server has started, open the following address in your browser:

http://127.0.0.1:8000

The frontend and API are both served through this address. Keep the terminal running while using the UI. To stop the server, press Ctrl+C.


