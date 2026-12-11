# Scientific Evidence Retrieval: Comparing Lexical, Semantic, and Hybrid Retrieval Approaches

## Project keywords

#information-retrieval, #scientific-literature, #semantic-search, #evidence-retrieval, #hybrid-retrieval, #project, #proposal

## Tutorial Video

The tutorial video is stored on Illinois Media Space: https://mediaspace.illinois.edu/media/t/1_71yeb9on

## Project description

When you read a scientific claim, you may want to find the study behind it or see whether another study reports a conflicting result. A keyword search can miss a relevant paper when its authors use different terms to describe the same finding. For our CS 410 project, we built a search tool that takes the claim itself as a query and returns a ranked list of abstracts to read.

We search the 5,183 scientific abstracts in the [SciFact benchmark](https://github.com/allenai/scifact). For individual claims, SciFact identifies the abstracts that experts marked as supporting or contradicting the claim. Those judgments let us measure how far down a list a reader would have to look to find the evidence. We compare keyword search with models that match claims and abstracts by meaning, then test whether combining the two moves relevant papers closer to the top.

SciFact claim 1088 says, "Silencing of Bcl2 is important for the maintenance and progression of tumors." The annotated paper (document `37549932`) describes the loss of leukemic cells after researchers eliminated BCL-2. SciFact labels the abstract as contradicting the claim. Tuned BM25 ranked it 74th, while the BGE-base dense retriever ranked it first.

BM25 and query likelihood with Dirichlet smoothing (QLD) score lexical matches. Dense retrievers use pretrained models to score the similarity between a claim and an abstract. Hybrid retrieval combines lexical and dense results using reciprocal rank fusion (RRF) or convex combination (CC).

To try claim 1088 yourself, follow [Getting started](#getting-started) through the first search. You can enter your own claim in the [web demo](#web-ui-and-fact-checking) or [reproduce the five-method comparison](#reproduce-the-five-method-comparison) from the command line. The evaluation reports nDCG@10, MAP@10, and Recall@10 across claims, along with scores for individual claims.

## Development results

We evaluated five runs on the 188 SciFact development claims with at least one annotated evidence abstract. Both supporting and contradicting abstracts counted as relevant. The nDCG@10 metric gives more credit when relevant abstracts rank near the top of the first ten results.

| Retrieval method | Mean nDCG@10 |
| --- | ---: |
| Tuned QLD (mu=750) | 0.8189 |
| Tuned BM25 | 0.8426 |
| BGE-base | 0.8781 |
| BM25 + BGE-base, reciprocal rank fusion (RRF) | 0.8788 |
| BM25 + BGE-base, weighted score fusion (CC) | **0.8954** |

Combining the scores worked best on this split, with 75% of the weight on BGE-base and 25% on BM25 after min-max normalization. Combining the ranks gave nearly the same result as BGE-base alone. [Reproduce the comparison, including QLD](#reproduce-the-five-method-comparison).

## Implementation information

Please see the [full retrieval report](docs/retrieval-report.md) for information on how the retrievers are implemented, as well as further analysis.

## Getting started

### Install dependencies

We tested this setup on Apple Silicon macOS. The Conda environment installs the pinned runtime packages, including Pyserini 2.4.0 and the web UI dependencies. From the repository root, create and activate the environment.

```bash
conda env create -f environment.yml
conda activate scientific-evidence-retrieval
```

If `conda activate` asks you to initialize Conda, run `conda init zsh` for zsh or `conda init bash` for Bash. Open a new terminal, return to the repository root, and run `conda activate scientific-evidence-retrieval` again.

To run the tests in the active Conda environment, install the test dependencies with `python3 -m pip install -e '.[dev]'`, then run `python3 -m pytest`.

### Load and index the dataset

Run these one-time setup commands from the repository root with the Conda environment active.

```bash
python3 -m scifact_search.cli prepare
python3 -m scifact_search.cli index-bm25
```

`prepare` reads the bundled SciFact files in `data/raw/scifact/` and writes the collection, queries, and available relevance judgments to `data/prepared/scifact/`. `index-bm25` builds the Lucene index in `indexes/bm25/` for both BM25 and QLD.

Pyserini may need access to `raw.githubusercontent.com` when building the index, starting the web app, or searching an existing index with BM25 or QLD. If indexing fails, check `indexes/bm25/indexing.log`. After fixing the cause, move the incomplete `indexes/bm25/` directory aside to keep the log. Rerun `python3 -m scifact_search.cli index-bm25` to rebuild the index at the standard path.

### Run your first search

```bash
python3 -m scifact_search.cli search-bm25 --top-k 3 \
  --query "Silencing of Bcl2 is important for the maintenance and progression of tumors."
```

The command prints three ranked papers as JSON, each with a title, abstract, document ID, and retrieval score. The annotated paper for claim 1088 ranks 72nd with the defaults. To see it at rank 74 with tuned BM25, change `--top-k 3` to `--top-k 100` and add `--k1 1.5 --b 0.5`. You can also replace the sample claim with your own or run the example above with `search-qld`.

## Web UI and fact checking

FastAPI serves the frontend, so you can use the UI without a separate frontend development server or a Node.js installation. From the repository root with the [Conda environment active](#install-dependencies), run the commands below in order. BM25 and QLD share the Lucene index. **Dense Vector** uses the BGE-base index, and **Hybrid Search (RRF)** uses both.

```bash
python3 -m scifact_search.cli prepare
python3 -m scifact_search.cli index-bm25 --reuse-existing
python3 -m scifact_search.cli index-dense --model bge-base --device cpu
python3 -m uvicorn scifact_search.api:app --app-dir src
```

The first [dense index build](#build-the-index-and-search) took about 32 minutes on the test Mac after the model loaded. For later launches, run just the final command.

Open http://127.0.0.1:8000, choose a method, enter a claim, and click **Search** to rank the abstracts. Hybrid Search (RRF) combines the BM25 and BGE-base rankings with `k=60`. The [batch evaluation](#evaluate-hybrid-retrieval) uses `k=10` for RRF and also runs weighted score fusion (CC).

In Performance Overview, select a topic to compare all four methods on one SciFact development claim. The demo uses BM25 `k1=0.9`, `b=0.4` and QLD `mu=1000`. The traditional retrieval report uses BM25 `k1=1.5`, `b=0.5` and QLD `mu=750`. The table reports nDCG@10, AP@10, P@10, R@10, and R@100.

### Optional fact checking

In the repository root, copy `.env.example` to `.env` and enter your key after `OPENAI_API_KEY=`. If you already have a `.env` file, edit that file instead.

Git ignores `.env`. You can also set `OPENAI_API_KEY` in your shell. Without a key, search and evaluation still work, and the **Fact-check** button stays disabled.

Fact-check retrieves the top 3 abstracts with the selected method. For each abstract, an OpenAI model assesses whether it supports the claim, contradicts it, or gives too little information to decide. The page shows the model's explanation and highlights the evidence sentences.

The server handles one fact check at a time. It makes one paid API call per abstract, in sequence, and never retries a failed call. A check takes a few seconds to a minute. If you start a new search or switch methods, the current check still runs to completion on the server. Keep the server on `127.0.0.1` because anyone who can reach it can make calls billed to your key.

At startup, the app reads `SCIFACT_LLM_MODEL` (default `gpt-6.1-terra`) and `SCIFACT_LLM_EFFORT` (default `low`) for the model and its reasoning effort. For either setting, an exported shell value overrides the value in the repository's `.env` file.

### Compatible desktop browsers

We recommend Chrome 94 or later, Firefox 78 or later, or Safari 16.0 or later.

## Evaluate BM25 on the development split

Use the Lucene index to rank abstracts for the development claims, then score the rankings against SciFact's relevance judgments.

```bash
python3 -m scifact_search.cli run-bm25 --split dev
python3 -m scifact_search.cli evaluate --split dev --runs runs/bm25-dev.trec
```

These commands use the default BM25 settings (`k1=0.9`, `b=0.4`) and write the metrics to `results/`. This run scores 0.8332 nDCG@10 on the 188 judged claims. The tuned BM25 run (`k1=1.5`, `b=0.5`) scores 0.8426 on the same claims. [Reproduce the tuned BM25 and QLD runs](docs/progress-report-traditional.md#reproducing-these-numbers).

## Query likelihood with Dirichlet smoothing (QLD)

QLD scores how likely an abstract's language model is to generate the words in a claim. It combines word frequencies from the abstract with frequencies from the whole corpus. A larger `mu` gives the corpus more weight. QLD uses the same Lucene index as BM25.

Try a search with the setting used in the report:

```bash
python3 -m scifact_search.cli search-qld --mu 750 --top-k 3 --query "vitamin D"
```

Generate the tuned QLD rankings used in the development comparisons.

```bash
python3 -m scifact_search.cli run-qld --split dev --mu 750 --output runs/qld-mu-750-dev.trec
```

The CLI and web demo default to `mu=1000`. We selected `mu=750` on the training split. It scored 0.8189 nDCG@10 on the 188 judged development claims. [Reproduce the BM25 and QLD comparison](docs/progress-report-traditional.md#reproducing-these-numbers).

## Dense retrieval

We used BGE-base for the dense retrieval comparisons. The examples below run on CPU to match that evaluation. For model settings and instructions on reproducing all dense results with `scripts/reproduce_dense.sh`, see [the dense retrieval guide](docs/dense-retrieval.md).

### Build the index and search

After running `prepare`, build the dense index from the repository root with the Conda environment active.

```bash
python3 -m scifact_search.cli index-dense --model bge-base --device cpu
```

The first build downloads BGE-base from Hugging Face if needed and embeds all 5,183 abstracts. On the test Mac, embedding took about 32 minutes after the model loaded. Later searches reuse the index in `indexes/dense/bge-base/`.

Search for claim 1088 again. BGE-base returns the annotated paper (document `37549932`) first in its three JSON results.

```bash
python3 -m scifact_search.cli search-dense --model bge-base --device cpu --top-k 3 \
  --query "Silencing of Bcl2 is important for the maintenance and progression of tumors."
```

### Compare BM25 and dense retrieval on the development split

Generate `runs/bm25-dev.trec` with the [BM25 commands above](#evaluate-bm25-on-the-development-split) if you haven't already. Then run BGE-base and evaluate both rankings.

```bash
python3 -m scifact_search.cli run-dense --model bge-base --split dev --device cpu

python3 -m scifact_search.cli evaluate --split dev \
  --runs runs/bm25-dev.trec runs/dense-bge-base-dev.trec \
  --output-dir results/dense-comparison
```

The evaluation prints a metrics table and saves `metrics_dev.csv` and `per_claim_dev.csv` in `results/dense-comparison/`. This command compares default BM25 (0.8332 nDCG@10) with BGE-base (0.8781) on the 188 judged development claims.

## Reproduce the five-method comparison

From the repository root in the active Conda environment, run these commands to reproduce Table 1 in the [full retrieval report](docs/retrieval-report.md#aggregate-retrieval-performance). They prepare the bundled data, build or reuse the indexes, and score all five methods on the same 188 judged development claims. The first dense build downloads BGE-base if needed. Embedding the abstracts took about 32 minutes on the test Mac.

```bash
python3 -m scifact_search.cli prepare
python3 -m scifact_search.cli index-bm25 --reuse-existing

python3 -m scifact_search.cli run-bm25 --split dev --k1 1.5 --b 0.5 --output runs/bm25-tuned-dev.trec
python3 -m scifact_search.cli run-qld --split dev --mu 750 --output runs/qld-mu-750-dev.trec
python3 -m scifact_search.cli run-dense --split dev --model bge-base --device cpu
python3 scripts/export_hybrid_dev.py --dense-index-root indexes/dense

python3 -m scifact_search.cli evaluate --split dev --runs runs/qld-mu-750-dev.trec runs/bm25-tuned-dev.trec runs/dense-bge-base-dev.trec runs/hybrid-rrf-dev.trec runs/hybrid-cc-dev.trec --output-dir results/report-comparison
```

Both hybrids use tuned BM25 and BGE-base. RRF uses `k=10`. CC gives 75% of the weight to the dense score. The evaluator writes the five-method summary to `results/report-comparison/metrics_dev.csv` and the individual claim scores to `results/report-comparison/per_claim_dev.csv`. Rerunning the commands refreshes those files.

## Evaluate hybrid retrieval

With all five [development runs](#reproduce-the-five-method-comparison) in `runs/`, score them together for the notebook's overall and subgroup tables. If you still need `runs/qld-mu-750-dev.trec`, follow the [QLD instructions](#query-likelihood-with-dirichlet-smoothing-qld).

```bash
python3 -m scifact_search.cli evaluate --split dev --runs runs/qld-mu-750-dev.trec runs/bm25-tuned-dev.trec runs/dense-bge-base-dev.trec runs/hybrid-rrf-dev.trec runs/hybrid-cc-dev.trec --output-dir results/hybrid-comparison
```

### Analyze the hybrid results

From the repository root, generate the claim-type labels for the development split.

```bash
python3 -m scifact_search.cli label-claims --split dev
```

The command writes `results/claim_types_dev.csv`. The [hybrid analysis notebook](docs/analyze_hybrid.ipynb) joins those labels with `results/hybrid-comparison/per_claim_dev.csv`.

Set the notebook kernel's working directory to the repository root. To run it in a terminal, use the same directory with the project environment active.

```bash
python3 -m pip install ipython~=9.19.1 pandas~=3.1.2 nbformat~=5.11.1
python3 -m IPython -c '%run docs/analyze_hybrid.ipynb'
```
