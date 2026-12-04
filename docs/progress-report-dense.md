# Progress report: dense retrieval

## What we built

Dense retrieval embeds each claim and each abstract (title plus text) with a pretrained sentence-embedding model and ranks abstracts by cosine similarity. We compared five models: MiniLM (`all-MiniLM-L6-v2`), BGE-small and BGE-base (`bge-*-en-v1.5`), E5-base (`e5-base-v2`) and a biomedical model, PubMedBERT (`S-PubMedBert-MS-MARCO`). Abstract embeddings are computed once and saved, so a run over all dev claims takes seconds on a laptop CPU.

All numbers below come from CPU runs, scored with `ir_measures` over the claims that have at least one supporting or contradicting abstract (505 train, 188 dev). Settings were chosen on train; dev was run once with the chosen settings.

## Model selection (train)

| Model | nDCG@10 | MAP@10 | Recall@10 | P@10 | Recall@100 |
|---|---|---|---|---|---|
| BM25 (k1=1.5, b=0.5) | 0.863 | 0.834 | 0.946 | 0.105 | 0.987 |
| **BGE-base** | **0.911** | **0.885** | **0.981** | **0.109** | **0.998** |
| BGE-small | 0.897 | 0.868 | 0.976 | 0.109 | 0.997 |
| E5-base | 0.875 | 0.843 | 0.962 | 0.107 | 0.992 |
| PubMedBERT | 0.868 | 0.838 | 0.954 | 0.106 | 0.994 |
| MiniLM | 0.817 | 0.776 | 0.928 | 0.103 | 0.989 |

BGE-base is best on every metric, so it is our dense model. Every model except MiniLM beats tuned BM25 on nDCG@10. The biomedical PubMedBERT model does not beat the general-purpose BGE models.

## Final comparison (dev)

| Method | nDCG@10 | MAP@10 | Recall@10 | P@10 | Recall@100 |
|---|---|---|---|---|---|
| BM25 (k1=1.5, b=0.5) | 0.843 | 0.808 | 0.937 | 0.102 | 0.972 |
| Dense (BGE-base) | **0.878** | **0.847** | **0.962** | **0.106** | **1.000** |

Dense retrieval improves nDCG@10 by 0.035 over BM25. It finds the relevant abstract in the top 100 for every dev claim, where BM25 misses 7 claims. This matters for the hybrid method, which combines candidates from both lists. P@10 is low for both methods because most claims have only one relevant abstract, which caps P@10 at about 0.1.

## Early failure analysis (dev, nDCG@10)

The two methods tie on 128 of the 188 claims, nearly all at a perfect score. Of the rest, dense is better on 37 and BM25 on 23. We labelled each claim by type with simple rules and compared the methods within each type:

| Claim type | Claims | BM25 | Dense | Dense better / BM25 better |
|---|---|---|---|---|
| Low word overlap with its abstract | 98 | 0.725 | 0.813 | 29 / 13 |
| High word overlap | 90 | 0.970 | 0.949 | 8 / 10 |
| Contains a rare corpus term | 65 | 0.944 | 0.904 | 4 / 10 |
| No rare term | 123 | 0.789 | 0.864 | 33 / 13 |
| Contains a number | 17 | 0.941 | 0.882 | 1 / 2 |
| Contains a negation | 17 | 0.882 | 0.860 | 1 / 1 |
| CONTRADICT claim | 64 | 0.767 | 0.862 | 19 / 7 |
| SUPPORT claim | 124 | 0.881 | 0.887 | 18 / 16 |

These results match our hypotheses so far:

- **Dense wins when the claim is worded differently from its abstract.** On low-overlap claims dense scores 0.088 higher. For example, for "Silencing of Bcl2 is important for the maintenance and progression of tumors", BM25 does not rank the relevant abstract in the top 10, while dense ranks it first.
- **BM25 wins when the claim hinges on a specific exact term**, such as a gene name or a drug name that appears in only a few abstracts. For example, for "Recurrent mutations occur frequently within CTCF anchor sites adjacent to oncogenes", BM25 ranks the relevant abstract first, while dense does not rank it in the top 10.
- **Dense helps most on CONTRADICT claims.** A plausible explanation is that contradicting abstracts often use different wording from the claim.

The number and negation groups have only 17 claims each, so we do not draw conclusions from them yet. Together, the two strongest patterns suggest the methods are complementary, which motivates the hybrid method.

## Next steps

- Report hybrid dev numbers with the settings chosen on train (convex combination, alpha=0.75), using the same evaluation command.
- Run the long-abstract experiment and check a sample of the claim-type labels by hand (by Nov 29).
- Document models, settings and reproduction commands (by Dec 6).

## Reproducing these numbers

```bash
python3 -m scifact_search.cli index-dense --model bge-base --device cpu
python3 -m scifact_search.cli run-dense --model bge-base --split dev --device cpu
python3 -m scifact_search.cli run-bm25 --split dev --k1 1.5 --b 0.5 \
  --output runs/bm25-tuned-dev.trec
python3 -m scifact_search.cli evaluate --split dev \
  --runs runs/bm25-tuned-dev.trec runs/dense-bge-base-dev.trec
python3 -m scifact_search.cli label-claims --split dev
```
