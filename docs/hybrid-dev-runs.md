# SciFact hybrid dev rankings

The two TREC runs cover the 188 SciFact dev claims with at least one annotated evidence abstract. Each file contains 100 results per claim in `qid Q0 docid rank score tag` format. The JSON sidecars record the method settings, CPU index details, and software versions.

Both runs use BM25 with `k1=1.5` and `b=0.5` and BGE-base (`BAAI/bge-base-en-v1.5`). RRF uses `rrf_k=10`. Convex combination uses `cc_alpha=0.75` on per-query min-max normalized scores, with weight 0.25 for BM25 and 0.75 for BGE-base. Each method combines the top 100 candidates from each retriever.

Follow the [Conda setup in the root README](../README.md#install-dependencies). Run these commands from the repository root in the activated environment.

```sh
python3 -m scifact_search.cli prepare
python3 -m scifact_search.cli index-bm25 --reuse-existing
python3 scripts/export_hybrid_dev.py --output-dir runs
```

The export script uses the project's hybrid implementation and loads the BGE-base revision recorded in the sidecars. It builds the CPU dense index if needed. The default directory is `indexes/dense-cpu`. To rebuild the abstract embeddings from the pinned revision, pass an unused directory to `--dense-index-root`. The exporter saves the rankings and metadata in the Git-ignored `runs/` directory by default.

From a checkout that includes the project evaluator, score the two exports together. This command assumes both run files are in `runs/`.

```sh
python3 -m scifact_search.cli evaluate --split dev \
  --runs runs/hybrid-rrf-dev.trec runs/hybrid-cc-dev.trec
```

[Project evaluator and dense-baseline settings](https://github.com/SamFHaines/cs410-project/blob/main/docs/progress-report-dense.md)
