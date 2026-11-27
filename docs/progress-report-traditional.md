# Progress report: traditional retrieval

## What we built

BM25 and QLD search the same Lucene index of 5,183 SciFact abstracts (title plus
text). `run-qld` saves ranked results, and `tune-qld` compares Dirichlet smoothing
values using the existing TREC writer and evaluation code.

We selected QLD's mu on train, then fixed **mu=750** for this dev comparison.
BM25 uses Alex's baseline settings, **k1=1.5, b=0.5**, with RM3 off. No parameters
were changed after inspecting dev results. Runs used Pyserini 2.4.0 and
ir_measures 0.4.3; the existing index was not rebuilt.

## Parameter selection (train)

We retrieved 100 abstracts for each of the 505 judged train claims (564 relevant
claim-document pairs). Supporting and contradicting abstracts both count as
relevant. The 13-value grid was fixed before the run; selection used unrounded
mean nDCG@10, with smaller mu breaking exact ties.

| QLD mu | Train nDCG@10 |
|---|---:|
| 10 | 0.850148 |
| 25 | 0.851958 |
| 50 | 0.851738 |
| 100 | 0.854028 |
| 250 | 0.851671 |
| 500 | 0.851935 |
| **750** | **0.854315** |
| 1000 | 0.851740 |
| 1500 | 0.848191 |
| 2000 | 0.846308 |
| 3000 | 0.840697 |
| 5000 | 0.832222 |
| 10000 | 0.809807 |

Mu=750 is 0.002575 above the default of 1000, but only 0.000287 above mu=100.
This selects a setting from the tested grid; it does not establish a meaningful
improvement. At mu=750, train MAP@10 is 0.824960, Recall@10 is 0.935479, P@10 is
0.103366 and Recall@100 is 0.981683.

## Final comparison (dev)

Both methods were run once over all 300 dev claims with a retrieval limit of
100. Evaluation includes only the **188 claims with relevance judgments**
(209 relevant claim-document pairs); the other 112 claims are excluded.
Every evaluated claim has 100 retrieved documents. No test searches were run.

| Method | nDCG@10 | MAP@10 | Recall@10 | P@10 | Recall@100 |
|---|---:|---:|---:|---:|---:|
| **BM25 (k1=1.5, b=0.5)** | **0.8426** | **0.8082** | **0.9365** | **0.1016** | **0.9723** |
| QLD (mu=750) | 0.8189 | 0.7808 | 0.9260 | 0.0989 | 0.9670 |

BM25 is higher on all five metrics. QLD's nDCG@10 is 0.0236 lower, so this
experiment does not support replacing BM25 with QLD. The BM25 numbers reproduce
Alex's reported baseline after rounding.

BM25 retrieves no relevant document in the top 100 for 4 claims; QLD does so for
5. Counting claims where **any** relevant document is missing gives 7 and 8,
respectively, because some claims have multiple relevant documents. P@10 is
low for both methods because the judged claims average only 1.11 relevant
documents each.

## Early failure analysis (dev, nDCG@10)

BM25 is better on **25 claims**, QLD on **7**, and they tie on **156**. Of those
ties, 129 are perfect scores and 9 are zero. These comparisons use unrounded
per-claim scores.

We reused Alex's `label_claims` rules unchanged. Low overlap means claim-word
coverage by a relevant title-plus-abstract is at or below the dev median
(0.625). A rare term is an alphabetic content word of at least four characters
appearing in 1-5 corpus documents. Categories overlap, so their counts should
not be added together.

| Claim type | Claims | BM25 | QLD | QLD better / BM25 better / ties |
|---|---:|---:|---:|---:|
| Low word overlap | 98 | 0.7254 | 0.6970 | 5 / 19 / 74 |
| High word overlap | 90 | 0.9702 | 0.9518 | 2 / 6 / 82 |
| Contains a rare corpus term | 65 | 0.9440 | 0.9266 | 1 / 4 / 60 |
| No rare term | 123 | 0.7890 | 0.7621 | 6 / 21 / 96 |
| Contains a number | 17 | 0.9408 | 0.9275 | 1 / 1 / 15 |
| Contains a negation | 17 | 0.8824 | 0.8529 | 0 / 1 / 16 |
| CONTRADICT claim | 64 | 0.7675 | 0.7167 | 4 / 14 / 46 |
| SUPPORT claim | 124 | 0.8814 | 0.8717 | 3 / 11 / 110 |

QLD has lower mean nDCG@10 in every listed group. Both methods struggle more
with low-overlap claims; QLD does not close that gap. The largest difference is
on CONTRADICT claims (0.0508), compared with 0.0096 on SUPPORT claims. This is a
retrieval result, not evidence that either method can determine whether a claim
is true. Number and negation groups each contain only 17 claims, so we avoid
general conclusions from them.

Examples below illustrate a QLD gain, BM25 gains and a shared top-10 failure.
They are selected cases, not a random sample. Each has one relevant document.

| Claim ID and text | Relevant doc ID | BM25 rank | QLD rank |
|---|---|---:|---:|
| 239: Cellular aging closely links to an older appearance. | 14079881 | 14 | 6 |
| 793: Mitochondria are uninvolved in apoptosis. | 8551160 | 1 | 5 |
| 718: Low nucleosome occupancy correlates with low methylation levels across species. | 17587795 | 1 | 4 |
| 1088: Silencing of Bcl2 is important for the maintenance and progression of tumors. | 37549932 | 74 | Outside top 100 |

For claim 239, QLD brings the supporting study on perceived age and telomere
length into the top 10. For claims 793 and 718, both methods retrieve the
contradicting abstract, but BM25 puts it first. For claim 1088, both fail in the
top 10; QLD also loses the relevant abstract from its top-100 candidates. These
rank differences do not by themselves explain which terms caused the changes.

For claim 793, Lucene's score explanation showed that QLD's top two results,
on lung inflammation and husbands' participation in childbirth, matched only
`uninvolved` (`uninvolv` after stemming). This term appears just twice in the
corpus and contributed 5.8216 and 5.6534, exceeding the relevant abstract's
total score of 4.5596. The relevant abstract was the shortest of the five
(67 indexed tokens; scoring length 64), so length normalization favored it.
These two off-topic results were promoted by the rare word's weight, not by
a length disadvantage for the relevant abstract.

The overlap labels use known relevant documents and are for retrospective
analysis, not a rule available to route unseen queries. Group comparisons are
descriptive; no statistical significance claim is made.

## Next steps

- Keep BM25 as the stronger traditional baseline and retain QLD as a comparison.
- Share the fixed dev runs and per-claim analysis with Victor for the combined
  evaluation. Do not retune mu on these dev results.
- Use the low-overlap failures to motivate a separate improvement experiment,
  with its settings selected on train before evaluation.

## Reproducing these numbers

Run from the repository root with the existing index and Python/Java dependencies.
Use new output paths to preserve previous runs.

```bash
python -m scifact_search.cli tune-qld --output-dir results/qld-train-rerun
python -m scifact_search.cli run-bm25 --split dev --top-k 100 --k1 1.5 --b 0.5 --output results/traditional-dev-rerun/runs/bm25-dev.trec
python -m scifact_search.cli run-qld --split dev --top-k 100 --mu 750 --output results/traditional-dev-rerun/runs/qld-mu-750-dev.trec
python -m scifact_search.cli evaluate --split dev --runs results/traditional-dev-rerun/runs/bm25-dev.trec results/traditional-dev-rerun/runs/qld-mu-750-dev.trec --output-dir results/traditional-dev-rerun/evaluation
python -m scifact_search.cli label-claims --split dev --output results/traditional-dev-rerun/claim_types_dev.csv
```

Train selection is saved in `results/qld-train-20261122/selection.json`.
The completed dev run is in `results/traditional-dev-20261122/`:

- `runs/`: TREC rankings and JSON settings for both methods.
- `analysis/summary.json`: full-precision aggregate metrics and counts.
- `analysis/per_claim_with_types_dev.csv` and `analysis/claim_type_metrics_dev.csv`:
  full-precision scores joined with labels, and group comparisons.
- `analysis/cases_dev.json`: relevant-document ranks and evidence text for selected cases.
- `analyze_dev.py`: local analysis script for saved runs. It accepts `--bm25`,
  `--qld` and a new `--output-dir`, and uses the existing evaluator and labeler.

These generated files, including the local analysis script, are ignored by Git.
The numeric results were independently checked directly from the saved rankings
and raw judgments; all per-claim and aggregate metrics agreed within 1e-12.
