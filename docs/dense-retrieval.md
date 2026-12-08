# Dense retrieval: models, settings and reproduction

This is the reference for the dense side of the project: which models we used, every setting that affects the numbers, and how to regenerate all of them from a clean clone. Results and their interpretation live elsewhere:

- `docs/progress-report-dense.md`: model selection on train, dense vs. BM25 on dev, and the first failure analysis by claim type.
- `docs/long-abstracts-and-label-check.md`: the long-abstract experiment, the prefix check and the hand check of the claim-type labels.
- `docs/hybrid-dev-runs.md`: the hybrid runs, which use the bge-base model described here.

## Models

All models are loaded with sentence-transformers from Hugging Face, pinned to a commit in `src/scifact_search/retrieval/encoders.py`.

| Name | Hugging Face model | Revision | Max tokens | Dim. | Query prefix | Abstract prefix | Normalized | Train nDCG@10 |
|---|---|---|---|---|---|---|---|---|
| `bge-base` | `BAAI/bge-base-en-v1.5` | `a5beb1e` | 512 | 768 | `Represent this sentence for searching relevant passages: ` | none | yes | **0.911** |
| `bge-small` | `BAAI/bge-small-en-v1.5` | `5c38ec7` | 512 | 384 | same as bge-base | none | yes | 0.897 |
| `e5-base` | `intfloat/e5-base-v2` | `f52bf8e` | 512 | 768 | `query: ` | `passage: ` | yes | 0.875 |
| `pubmedbert` | `pritamdeka/S-PubMedBert-MS-MARCO` | `96786c7` | 350 | 768 | none | none | no | 0.868 |
| `minilm` | `sentence-transformers/all-MiniLM-L6-v2` | `1110a24` | 256 | 384 | none | none | yes | 0.817 |

BM25 (`k1=1.5, b=0.5`) scores 0.863 on the same claims.

**bge-base is our dense model.** It was best on every metric on train (nDCG@10, MAP@10, Recall@10, P@10 and Recall@100), and it is the dense half of the hybrid runs. The biomedical PubMedBERT model did not beat the general-purpose BGE models.

Notes on the models:
- **Revisions:** the table shows the first 7 characters; the full hashes are in `encoders.py`. The main revision of `pubmedbert` contains only `pytorch_model.bin`, so transformers loads its weights from the Hugging Face bot's safetensors conversion of that file (`refs/pr/10`, `9504c2b`). Our code does not pin that conversion.
- **Max tokens:** longer inputs are cut off. This affects 455 of the 5,183 abstracts for the bge models; the long-abstract doc measures the effect.
- **Normalization:** with normalized embeddings, the dot product is cosine similarity. PubMedBERT was trained for the raw dot product, so its embeddings are left unnormalized.
- **Ablations:** `bge-base-noprefix`, `e5-base-noqueryprefix` and `e5-base-noprefix` are the same models without their prefixes. They exist only for the prefix check.

## Settings

Unless a command says otherwise, every dense number we report uses these settings.

**Text**
- **Abstracts:** the title followed by the abstract sentences, joined with single spaces. This is the `contents` field of `data/prepared/scifact/collection/corpus.jsonl`, the same text BM25 indexes.
- **Claims:** the claim text exactly as given in SciFact.
- **Prefixes:** each model's prefix is always passed explicitly (an empty string when it has none), so sentence-transformers never adds a default prompt of its own.

**Scoring**
- **Score:** the dot product of the claim and abstract embeddings, computed in float64.
- **Ties:** broken by document ID as a string, descending, which matches `trec_eval`.
- **Depth:** run files keep the top 100 abstracts per claim, for every claim in the split.

**Encoding**
- **Device:** reported numbers use the CPU (`--device cpu`).
- **Batch size:** 32.

**Passage variants (long-abstract experiment only)**
- **Passages:** non-overlapping windows of consecutive sentences, each prefixed with the title. An abstract's score is the best score among its passages.
- **Modes:** `long` splits only the abstracts the model would cut off, `long-head` is a control that splits only the part the model sees, and `all` splits every abstract.
- **Window:** 3 sentences, chosen on train.

**Evaluation**
- **Metrics:** `ir_measures` 0.4.3 computes nDCG@10, AP@10 (reported as MAP@10), R@10, P@10 and R@100.
- **Claims scored:** only claims with at least one relevant abstract (505 train, 188 dev). A judged claim missing from a run scores 0.
- **Relevance:** SUPPORT and CONTRADICT abstracts both count as relevant (relevance 1).

**Protocol:** models, windows and other settings were chosen on train, and dev was run once with the chosen settings. The test split has no published relevance judgments and was never used.

### Open decision

Splitting every abstract into 3-sentence passages (`all`) gives bge-base its best dev score (0.896 against 0.878), but the gain is not significant (sign test p = 0.44). We have not adopted it. If the team does, the hybrid's weight (`cc_alpha`) must be re-tuned on train, because it was chosen with whole-abstract dense scores.

## Reproducing everything

### Environment

For the current release, use the Conda environment with NumPy 2.5.5, Pyserini 2.4.0 and Java 25 described in the [README setup instructions](../README.md#install-dependencies).

We used Python 3.13.3 on Apple Silicon macOS with the following library versions for the dense progress report.

| Library | Version |
|---|---|
| numpy | 1.26.4 |
| torch | 2.14.0 |
| transformers | 5.16.1 |
| sentence-transformers | 6.1.0 |
| tokenizers | 0.23.1 |
| huggingface-hub | 1.29.0 |
| safetensors | 0.8.0 |
| ir_measures | 0.4.3 |

`constraints.txt` records the first seven library versions in the table. `pyproject.toml` pins `ir_measures` to 0.4.3. The original environment also included Pyserini 0.21.0. The BM25 run files omit its version.

The release requires Pyserini 2.4.0, which needs NumPy 2 or later. That requirement conflicts with the report's NumPy 1.26.4 pin. To reproduce the runs with the original versions, use a separate checkout at commit `683219d` and a separate Python 3.13.3 environment. Follow the [archived environment instructions](https://github.com/SamFHaines/cs410-project/blob/683219dc957a294109e1d47c46ba12c95f783162/docs/dense-retrieval.md#environment).

### One command

Run from the repository root after installing:

```bash
scripts/reproduce_dense.sh                 # everything
SKIP_BM25=1 scripts/reproduce_dense.sh     # skip the BM25 runs
```

The script runs every step below in order, with `--device cpu` everywhere. With `SKIP_BM25=1` the outputs are the same, minus the BM25 rows. It only reads the raw SciFact files committed in `data/raw/scifact/`.

- **Downloads:** The first run downloads about 2 GB for the five dense models. Once they're cached, use `HF_HUB_OFFLINE=1 SKIP_BM25=1 scripts/reproduce_dense.sh` for an offline dense-only run. With BM25 enabled, the quickstart's Pyserini 2.4.0 may still need access to `raw.githubusercontent.com`.
- **Run time:** about 1.5 hours on an Apple M-series laptop CPU, estimated from the step times of our clean run. That run took longer because the laptop slept during the bge-base step. Most of the time goes to embedding the corpus and the passages:
  - **Corpus embeddings:** about 9 minutes for each base-size model (bge-base, e5-base, PubMedBERT and the three ablations), 3 minutes for bge-small and 1 minute for MiniLM.
  - **Passage embeddings:** about 22 minutes for bge-base and 8 minutes for bge-small.
  - **Everything else:** searching, evaluating and comparing take seconds per command.
- **Reruns:** Dense indexes rebuild automatically when the model, revision, prefixes, normalization, maximum sequence length, or document text changes. With BM25 enabled, the script builds a missing index and reuses a valid one. If the BM25 index is stale or incomplete, the script stops before the dense runs. Move `indexes/bm25/` aside and rerun the script to rebuild it.

### What each step produces

| Step | Commands | Outputs | Check |
|---|---|---|---|
| Prepare data | `prepare` | `data/prepared/scifact/` | 5,183 abstracts |
| Model comparison (train) | `index-dense`, `run-dense` for the five models; `run-bm25`; `evaluate --split train` | `runs/dense-<model>-<split>.trec`, `results/metrics_train.csv` | bge-base nDCG@10 0.9108 |
| Dense vs. BM25 (dev) | `evaluate --split dev` | `results/metrics_dev.csv`, `results/per_claim_dev.csv` | bge-base 0.8781, BM25 0.8426 |
| Claim types | `label-claims` | `results/claim_types_<split>.csv` | 188 dev rows |
| Long abstracts | `run-dense-split`, `evaluate`, `compare-long-abstracts` | `runs/dense-<model>-<mode>-w<W>-<split>.trec`, `results/long-abstracts/` | bge-base `all` w3 dev 0.8964 |
| Prefix check | `index-dense`, `run-dense` for the ablations; `evaluate` | `results/label-check/metrics_<split>.csv` | e5-base-noprefix dev 0.8623 |
| Label sample | `sample-claim-labels --split dev` | `results/label-check/claim_label_sample_dev.csv` | 40 claims; our judgments are in `docs/claim_label_check_dev.csv` |

`indexes/`, `runs/` and `results/` are not committed. Each run file has a `.trec.json` file next to it recording the model, device, settings and library versions that produced it. Runs made after the revision pinning also record the revision.

### How exact is it?

On the same platform and library versions, a clean rerun reproduces the run files and metrics exactly; we checked this with a clean checkout (see below). Other CPUs, operating systems or library versions can change scores in the last decimal places. That can occasionally swap two near-tied abstracts, so metrics may move in the third or fourth decimal place. GPU and Apple-GPU (`mps`) results differ more, which is why reported numbers use the CPU.

**The device is not part of an index's fingerprint.** It is recorded, but switching devices alone does not trigger a rebuild. An index built without `--device cpu` stays in place until you rebuild it with `index-dense --model <m> --device cpu --force`. Any command that builds an index (`index-dense`, `run-dense`, `search-dense`, `run-dense-split`, or `open_dense_retriever` from Python) should get `--device cpu` (or `device="cpu"`) when the index may not exist yet.

**After pulling the revision pinning,** every existing dense index is out of date once, because the fingerprint now includes the revision. That covers the corpus indexes, the ablation indexes and the passage indexes. The simplest fix is to rerun `scripts/reproduce_dense.sh`, which rebuilds them all on the CPU. To rebuild just the main corpus indexes:

```bash
for m in minilm bge-small bge-base e5-base pubmedbert; do
  python3 -m scifact_search.cli index-dense --model $m --device cpu
done
```

Ablation indexes rebuild the same way, and passage indexes rebuild through `run-dense-split ... --device cpu`. The hybrid exporter, `scripts/export_hybrid_dev.py`, keeps its own CPU index in `indexes/dense-cpu`. It rebuilds that index on its next run.

### Verification

On Nov 30, 2026 we ran `scripts/reproduce_dense.sh` in a clean checkout, offline, with empty `indexes/`, `runs/` and `results/` directories. It reproduced the files behind our reported numbers exactly:
- **Embeddings:** all 14 embedding files (8 corpus, 6 passage) were identical bit for bit.
- **Run files:** all 34 were identical, including BM25.
- **Results:** every row of the 27 results CSVs was reproduced, including the claim-type labels and the label-check sample.

Four of the CSVs also gained rows: the train long-abstract metrics and per-claim files for each bge model. The script evaluates the long-head run there, which we originally scored only through `compare-long-abstracts`.

## Known limitations

- **Truncation:** abstracts longer than a model's max length are cut off in the main runs. The long-abstract experiment shows this costs bge-base almost nothing on SciFact.
- **No fine-tuning:** all models are used off the shelf; fine-tuning and cross-encoder reranking were optional and not done.
- **Evaluation depth:** with mostly one relevant abstract per claim, P@10 is capped near 0.1, and many claims tie at a perfect score. Differences between the top models rest on a minority of claims, so read small gaps (below about 0.01 nDCG@10) as ties.
- **Claim-type labels:** these are rule-based. The hand check found the negation, number and acronym labels reliable, and the rare-term label noisy.
