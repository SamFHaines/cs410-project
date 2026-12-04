# Long abstracts and label checks

All runs are on CPU and scored with `evaluate` (nDCG@10 unless stated) over the judged claims: 505 train and 188 dev. Settings were chosen on train; dev was run once with the chosen settings.

## 1. Does cutting off long abstracts lose relevant information?

Embedding models read at most 512 tokens (bge-base and bge-small) and silently drop the rest. 455 of the 5,183 abstracts (8.8%) are longer than that. Relevant abstracts are long more often than average: 23% of relevant claim–abstract pairs on train and 20% on dev involve a long abstract. 123 train claims and 39 dev claims have at least one long relevant abstract.

### Methods

Each long abstract is split into passages of consecutive sentences, each prefixed with the title, and the abstract gets its best passage's score. We compare four ways to score abstracts:

| Method | Long abstracts | Other abstracts |
|---|---|---|
| Truncate (baseline) | Whole abstract, cut at 512 tokens | Whole abstract |
| Long-head (control) | Passages from only the sentences the model fully sees before the cut | Whole abstract |
| Long | Passages covering the whole abstract | Whole abstract |
| All (secondary) | Passages | Passages |

Taking the best of several passage scores could favour long abstracts regardless of relevance, and relevant abstracts are more often long. The long-head control separates the two effects:
- **Long vs. long-head:** the effect of recovering the cut-off text.
- **Long-head vs. truncate:** the effect of splitting and pooling alone.

The window size, 3 or 5 sentences, was chosen on train for `long` and `all`. Window 3 won for both models in both modes, and `long-head` uses the same window as `long`.

### Results

| Model | Split | Truncate | Long-head | Long | All |
|---|---|---|---|---|---|
| bge-base | train | 0.911 | 0.903 | 0.912 | 0.923 |
| bge-base | dev | 0.878 | 0.874 | 0.878 | **0.896** |
| bge-small | train | 0.897 | 0.893 | 0.901 | 0.908 |
| bge-small | dev | 0.864 | 0.862 | 0.863 | 0.870 |

The planned comparisons are on claims whose relevant abstract is cut off. The truncated model sees the sentence containing the cut only partly, and `long-head` leaves that sentence out. So the cleanest subset is "evidence after the cut sentence": claims whose evidence lies entirely in sentences the truncated model never sees (16 train, 6 dev). The table shows the nDCG@10 change, with wins / ties / losses across claims:

| Comparison | Claims | bge-base train | bge-base dev | bge-small train | bge-small dev |
|---|---|---|---|---|---|
| Long vs. long-head | evidence after the cut sentence | +0.106 (6/8/2) | +0.002 (1/5/0) | +0.100 (6/10/0) | +0.009 (1/5/0) |
| Long vs. truncate | evidence after the cut sentence | −0.012 (3/9/4) | +0.001 (1/5/0) | +0.060 (5/9/2) | +0.004 (1/5/0) |
| Long vs. long-head | any long relevant abstract | +0.035 (12/109/2) | +0.024 (3/36/0) | +0.033 (12/111/0) | +0.013 (3/36/0) |
| Long-head vs. truncate | any long relevant abstract | −0.028 (8/96/19) | −0.023 (0/35/4) | −0.010 (7/102/14) | +0.002 (1/36/2) |
| Long vs. truncate | any long relevant abstract | +0.008 (12/99/12) | +0.001 (3/35/1) | +0.023 (13/105/5) | +0.015 (4/34/1) |

Claim counts per subset: 123 train and 39 dev claims have any long relevant abstract. 16 train and 6 dev claims have all their evidence after the cut sentence. The comparison CSVs also report the looser "all evidence past the cut" subset (31 train, 13 dev), which includes evidence in the partly seen cut sentence.

### What we conclude

- **The cut-off text does carry signal.** On train, passages from the cut-off text lift claims whose evidence lies only there by about +0.10 nDCG@10 over the control, for both models (12 wins and 2 losses combined).
- **Truncation rarely hurts in practice.** The truncated whole-abstract embedding already ranks most of these abstracts well, apparently because the visible start of the abstract identifies its topic. On the 6 dev claims with evidence only after the cut, truncated bge-base already scores 0.993. Net, `long` gains nothing over truncation for bge-base (−0.012 on the strict train subset, +0.001 on dev). bge-small gains a little (+0.023 on train and +0.015 on dev for claims with any long relevant abstract).
- **Splitting the visible part hurts.** `long-head` is worse than truncation for bge-base (−0.028 train, −0.023 dev on claims with a long relevant abstract), so recovering the tail mostly cancels a loss from splitting.
- **This isn't a length bias.** Taking the best of several passage scores does push long abstracts up slightly: long non-relevant abstracts in the top 10 rise from 1.00 to 1.09 per dev claim (0.95 to 1.03 on train) going from `long-head` to `long` for bge-base. That costs nothing measurable, though. On claims with no long relevant abstract, `long` and `long-head` tie on every claim for bge-base (382 train, 149 dev). For bge-small, `long` loses 2 claims and wins 1 on train, and loses 2 on dev. Where the tail adds no evidence (evidence entirely before the cut), the gain is small: +0.014 for bge-base and +0.011 for bge-small on train.
- **Splitting every abstract into 3-sentence passages is the best dense variant on both splits, but not significantly.** bge-base reaches 0.923 on train (52 claims better, 37 worse, p = 0.14) and **0.896 on dev** against 0.878 for truncation (24 better, 18 worse, p = 0.44). Most of the dev gain is on claims with no long relevant abstract (+0.020), so it comes from scoring at passage level, not from avoiding truncation. It is a candidate dense setting. Using it in the hybrid method would mean re-tuning the hybrid's weight on train, because that weight was chosen with truncated dense scores.

The p-values in the comparison CSVs are exact two-sided sign tests, uncorrected for multiple comparisons. Treat them as descriptive; conclusions rest only on the planned comparisons above.

## 2. Prefix check (the design doc's "label check")

bge and e5 were trained with fixed text added to their inputs. bge adds an instruction to each claim. e5 adds "query: " to each claim and "passage: " to each abstract. We reran each model without that text:

| Model | Train | Dev |
|---|---|---|
| bge-base (with instruction) | 0.911 | 0.878 |
| bge-base, no query instruction | 0.913 | 0.878 |
| e5-base (with prefixes) | 0.875 | 0.858 |
| e5-base, no "query: " | 0.864 | 0.853 |
| e5-base, no prefixes | 0.860 | 0.862 |

- **bge-base doesn't care.** Removing the instruction changes nDCG@10 by at most 0.002, which matches BGE v1.5's documentation saying the instruction is optional.
- **e5-base is slightly sensitive.** Removing its prefixes costs 0.011–0.015 on train, but the dev results are mixed: removing both prefixes is +0.004. The effect is small next to the differences between models (0.82–0.91 on train).
- **Sanity checks passed.** The abstract embeddings were identical where the abstract prefix did not change: bge-base vs. its no-instruction variant, and e5-base vs. its query-only variant.

## 3. Hand check of the claim-type labels

We checked the claim-type labels by hand on 40 dev claims (`sample-claim-labels --split dev`, seed 0). The sample was stratified so each label had at least 5 positives and 5 negatives. The person who checked them also wrote the rules. Each label was judged against its intent (for example, "does the claim name a specialized entity?"), not against the rule's literal definition. `low_overlap` was not checked, because it is an exact measurement rather than a heuristic. Per-claim judgments are in `docs/claim_label_check_dev.csv`.

| Label | Correct positives | Correct negatives |
|---|---|---|
| `has_negation` | 7 / 7 | 33 / 33 |
| `has_number` | 6 / 7 | 33 / 33 |
| `has_acronym_or_symbol` | 20 / 21 | 19 / 19 |
| `has_rare_term` | 11 / 16 | 23 / 24 |
| `has_specialized_name` | 25 / 28 | 8 / 12 |

Errors found:
- **Numbers:** "two component systems" is a biology term, not a figure (claim 1019).
- **Acronyms and symbols:** "US" in a health-care claim is a country. The rule matches it by design, but it isn't the kind of technical acronym the label is meant to capture (claim 1185).
- **Rare terms, wrong flags:**
  - ordinary words: "repairs" (613), "save" and "donation" (1185);
  - process words rather than names: "phosphotransfer" (1019), "browning" (1107);
  - "twitch" (1303), where the real drug name, Tirasemtiv, appears in no abstract and so can't be counted as rare.
- **Rare terms, missed:** "Galliformes" (233) appears in no abstract.
- **Specialized names, missed:** names with neither capitals-and-digits nor rarity in the corpus — ACE inhibitors (113), Galliformes (233), West Nile virus (1021), Vitamin D (1368).

Negation, numbers and acronyms are reliable. `has_rare_term` is the noisiest label: 5 of its 16 flags were wrong. `has_specialized_name` is acronym/symbol OR rare term, so it inherits both labels' errors. Of the 29 sampled claims that do name something specialized, it caught 25 (86%). However, 4 of the 12 claims it marked as having no specialized name actually had one. Comparisons by claim type should rely mainly on negation, numbers and acronyms, and treat the rare-term results as suggestive.

## Reproducing

```bash
# Long abstracts (repeat for bge-small); window chosen on train
for mode in long all; do for w in 3 5; do
  python3 -m scifact_search.cli run-dense-split --model bge-base --split train --mode $mode --window $w --device cpu
done; done
python3 -m scifact_search.cli run-dense-split --model bge-base --split train --mode long-head --window 3 --device cpu
for mode in long long-head all; do
  python3 -m scifact_search.cli run-dense-split --model bge-base --split dev --mode $mode --window 3 --device cpu
done
python3 -m scifact_search.cli compare-long-abstracts --split dev --baseline runs/dense-bge-base-dev.trec \
  --runs runs/dense-bge-base-{long-head,long,all}-w3-dev.trec
python3 -m scifact_search.cli compare-long-abstracts --split dev --baseline runs/dense-bge-base-long-head-w3-dev.trec \
  --runs runs/dense-bge-base-long-w3-dev.trec

# Prefix check
for m in bge-base-noprefix e5-base e5-base-noqueryprefix e5-base-noprefix; do
  python3 -m scifact_search.cli run-dense --model $m --split dev --device cpu
done
python3 -m scifact_search.cli evaluate --split dev --output-dir results/label-check \
  --runs runs/dense-{bge-base,bge-base-noprefix,e5-base,e5-base-noqueryprefix,e5-base-noprefix}-dev.trec

# Claim-type label sample for the hand check
python3 -m scifact_search.cli sample-claim-labels --split dev
```
