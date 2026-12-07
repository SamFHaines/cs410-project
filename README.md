# Scientific Evidence Retrieval: Comparing Lexical, Semantic, and Hybrid Retrieval Approaches

## Project Keywords

#information-retrieval, #scientific-literature, #semantic-search, #evidence-retrieval, #hybrid-retrieval #project #proposal

## Project Description

Scientific literature contains a large amount of information that can be difficult to retrieve using traditional keyword-based search. In particular, a scientific claim may use terminology that differs from the terminology used in relevant evidence, making purely lexical retrieval methods less effective. This project compares approaches for retrieving scientific evidence relevant to a given claim.

The [SciFact benchmark](https://github.com/allenai/scifact) contains scientific claims, abstracts, and expert relevance judgments. We compare lexical retrieval with BM25 and query likelihood with Dirichlet smoothing (QLD), dense retrieval with pretrained models, and hybrid retrieval using reciprocal rank fusion and convex combination.

We evaluate retrieval effectiveness using standard information-retrieval metrics such as nDCG@10, MAP@10, and Recall@10, along with additional metrics where appropriate. We analyze cases where different retrieval approaches succeed or fail to understand their strengths and limitations. Finally, we develop a lightweight interactive demonstration that allows users to enter a scientific claim and inspect the retrieved evidence, while keeping the primary evaluation independent and reproducible.

## Getting started

### Install dependencies

We tested this setup on Apple Silicon macOS. From the repository root, create and activate the Conda environment.

```bash
conda env create -f environment.yml
conda activate scientific-evidence-retrieval
```

If conda activate asks you to initialize Conda, run conda init zsh for zsh or conda init bash for Bash. Open a new terminal, return to the repository root, and retry conda activate scientific-evidence-retrieval.

### Load and index the dataset

From the repository root, run these one-time setup commands in the activated environment.

```bash
python3 -m scifact_search.cli prepare
python3 -m scifact_search.cli index-bm25
```

`prepare` reads the bundled SciFact files in `data/raw/scifact/` and writes the collection, queries, and available relevance judgments to `data/prepared/scifact/`. `index-bm25` builds the Lucene index shared by BM25 and QLD in `indexes/bm25/`.

Pyserini may need access to `raw.githubusercontent.com` during indexing. If the build fails, inspect `indexes/bm25/indexing.log`. After resolving the cause, move the incomplete `indexes/bm25/` directory aside to preserve the log, then rerun `python3 -m scifact_search.cli index-bm25` to rebuild at the standard path.

### Run your first search

```bash
python3 -m scifact_search.cli search-bm25 --top-k 3 \
  --query "Two variants of chromosome 6q21 are associated with radiation therapy-induced second malignancies in pediatric Hodgkin lymphoma patients."
```

The command prints JSON with three ranked papers. Each hit includes its title, abstract, document ID, and retrieval score. Replace the example claim with your own to search the same index.

To try QLD with the same claim, replace `search-bm25` with `search-qld` in the example and keep the same flags.

## Web UI and fact checking

The frontend is served by the FastAPI backend. You don't need a separate frontend development server or Node.js installation to run the UI.

```bash
python3 -m pip install -e '.[bm25,ui]'
uvicorn scifact_search.api:app --app-dir src
```

Open http://127.0.0.1:8000. **Search** ranks abstracts with the selected method. **Fact-check** retrieves the top 3 abstracts with the same method and asks an OpenAI model whether each one supports or contradicts the claim, or doesn't give enough information. It shows the model's explanation and highlights the evidence sentences. A check makes one API call per abstract, one after another, so it takes a few seconds to a minute.

- Performance Overview: Compare retrieval methods using standard information-retrieval metrics on selected SciFact development-set claims. The displayed metrics include nDCG@10, AP@10, P@10, R@10, and R@100.
- **API key:** fact checking needs `OPENAI_API_KEY`, set in the environment or in a `.env` file at the repository root. `.env` is gitignored. Without a key, the Fact-check button is disabled and the page says why.
- **Model:** `SCIFACT_LLM_MODEL` (default `gpt-6.1-terra`) and `SCIFACT_LLM_EFFORT` (default `low`) choose the model and its reasoning effort.
- **One at a time:** the server runs one fact check at a time and never retries a failed OpenAI call, to keep API spend bounded. A check abandoned in the page (by searching or switching methods) keeps running on the server until it finishes. Keep the server on `127.0.0.1`; anyone who can reach it can spend the key.

## Evaluate BM25 on the development split

Use the same index to run BM25 over the SciFact development claims and score the results against the dataset's relevance judgments.

```bash
python3 -m scifact_search.cli run-bm25 --split dev
python3 -m scifact_search.cli evaluate --split dev --runs runs/bm25-dev.trec
```

The evaluation prints retrieval metrics for the judged development claims and writes the results to `results/`.

## Dense retrieval

BGE-base is the dense model used in the project's retrieval comparisons. These examples run on CPU to match the evaluation setup.

Models, settings, and how to regenerate every dense number (`scripts/reproduce_dense.sh`) are documented in `docs/dense-retrieval.md`.

### Build the index and search

After running `prepare`, build the dense index from the repository root in the activated Conda environment.

```bash
python3 -m scifact_search.cli index-dense --model bge-base --device cpu
```

The first build downloads BGE-base from Hugging Face if needed and embeds all 5,183 abstracts. On the test Mac, embedding took about 32 minutes after the model loaded. Subsequent searches reuse the index saved in `indexes/dense/bge-base/`.

Once the index is ready, search for the same claim you tried with BM25. The command returns three ranked abstracts in JSON.

```bash
python3 -m scifact_search.cli search-dense --model bge-base --device cpu --top-k 3 \
  --query "Two variants of chromosome 6q21 are associated with radiation therapy-induced second malignancies in pediatric Hodgkin lymphoma patients."
```

### Compare BM25 and dense retrieval on the development split

Generate the dense run and evaluate it alongside the BM25 run from the preceding section. Run the BM25 evaluation example first if you have yet to generate `runs/bm25-dev.trec`.

```bash
python3 -m scifact_search.cli run-dense --model bge-base --split dev --device cpu

python3 -m scifact_search.cli evaluate --split dev \
  --runs runs/bm25-dev.trec runs/dense-bge-base-dev.trec \
  --output-dir results/dense-comparison
```

The evaluation prints a metrics table and saves `metrics_dev.csv` and `per_claim_dev.csv` in `results/dense-comparison/`. The project's CPU evaluation of BGE-base reported 0.878 nDCG@10 over 188 judged development claims.

## Evaluate hybrid retrieval

After building the BM25 and BGE-base indexes and generating `runs/dense-bge-base-dev.trec` in the preceding section, export rankings for reciprocal rank fusion (RRF) and convex combination (CC). The exporter reuses the CPU dense index. The tuned BM25 baseline uses the same BM25 settings as the hybrid methods.

```bash
python3 scripts/export_hybrid_dev.py --dense-index-root indexes/dense

python3 -m scifact_search.cli run-bm25 --split dev --k1 1.5 --b 0.5 \
  --output runs/bm25-tuned-dev.trec

python3 -m scifact_search.cli evaluate --split dev \
  --runs runs/bm25-tuned-dev.trec runs/dense-bge-base-dev.trec \
         runs/hybrid-rrf-dev.trec runs/hybrid-cc-dev.trec \
  --output-dir results/hybrid-comparison
```

The evaluation prints a comparison across 188 judged development claims and saves the results in `results/hybrid-comparison/`.

### Analyze the hybrid results

From the repository root, generate the claim-type labels for the development split.

```bash
python3 -m scifact_search.cli label-claims --split dev
```

The command writes `results/claim_types_dev.csv`. The [hybrid analysis notebook](docs/analyze_hybrid.ipynb) joins those labels with `results/hybrid-comparison/per_claim_dev.csv`. Run the notebook with the repository root as the kernel's working directory.
