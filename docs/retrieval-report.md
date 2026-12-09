# Comparative Analysis of Traditional, Dense, and Hybrid Retrieval Methods for Scientific Evidence Search

## Introduction

This study investigates methods for retrieving relevant scientific evidence in response to the growing volume of scientific literature. The evaluation encompasses traditional lexical retrieval, dense retrieval, and hybrid retrieval approaches. Traditional lexical retrieval methods identify documents through term matching, but may fail when claims and relevant abstracts express similar concepts using different terminology. Dense retrieval addresses this limitation by representing queries and documents as semantic embeddings. Hybrid retrieval combines lexical and semantic signals to leverage their complementary strengths.

This project evaluates whether hybrid retrieval enhances scientific evidence retrieval compared to traditional lexical and dense retrieval methods. The SciFact benchmark, which contains scientific claims, abstracts, and expert relevance judgments, is utilized. The corpus comprises 5,183 scientific abstracts represented by their titles and text. Both supporting and contradicting abstracts are considered relevant for retrieval evaluation.

We compare two lexical retrieval methods, BM25 and query likelihood with Dirichlet smoothing (QLD), and five pretrained dense retrieval models. We also combine BM25 and BGE-base using reciprocal rank fusion (RRF) and convex combination (CC). Retrieval effectiveness is measured primarily using nDCG@10, MAP@10, and Recall@10. Claim-level performance and selected subgroups are also examined to determine the conditions under which each retrieval approach performs optimally.

## Methodology

All retrieval approaches use the same SciFact corpus and evaluation framework. The corpus contains 5,183 scientific abstracts represented by their titles and text. The training split contains 505 claims with relevance judgments and is used for parameter and model selection. The development split contains 188 judged claims and is used for the final comparisons. Both supporting and contradicting abstracts are considered relevant. Each method retrieves up to 100 abstracts per claim.

## Software Implementation

The retrieval system is implemented in Python using a modular architecture that separates data representation, indexing, retrieval, and evaluation. Shared domain models define the main entities, including sentences, abstracts, evidence, claims, queries, and search results. These abstractions ensure consistent data representations across retrieval methods.

The implementation separates lexical and dense indexing workflows. Lexical retrieval uses Pyserini and a shared Lucene index containing the SciFact abstracts. Dense retrieval is organized into three main modules: *encoders.py* handles text encoding and pretrained models, *dense.py* implements vector-based retrieval, and *dense_indexing.py* generates and stores document embeddings.

The system supports independent retrieval implementations and hybrid fusion, reusing the same dataset representations. Dense embeddings are precomputed and stored to prevent redundant encoding of the corpus during experimentation.

An application interface is provided for interacting with the retrieval methods. However, the experimental results reported in this study were generated independently using dedicated command-line scripts and evaluation workflows. These workflows produce ranked retrieval runs and utilize *ir_measures* to calculate evaluation metrics, including nDCG@10, MAP@10, Recall@10, P@10, and Recall@100. This separation enables both the application and experimental evaluation to use the same retrieval components without coupling the evaluation process to the user interface.

See the [command-line interface](../src/scifact_search/cli.py), [web API](../src/scifact_search/api.py), [retriever implementations](../src/scifact_search/retrieval/), and [evaluation code](../src/scifact_search/evaluation.py).

### Traditional Lexical Retrieval

Two traditional lexical retrieval methods were evaluated: BM25 and Query Likelihood with Dirichlet smoothing (QLD). Both rely on lexical evidence but employ different probabilistic approaches to estimate document relevance.

**BM25** is a probabilistic ranking function based on term frequency, inverse document frequency, and document-length normalization. Term frequency captures how frequently a query term appears in a document, while inverse document frequency gives greater importance to terms that occur in fewer documents. Document-length normalization reduces the tendency to favor longer documents.

Its scoring function is:

$$
\operatorname{BM25}(D,Q)=
\sum_{t\in Q}
\operatorname{IDF}(t)
\frac{f(t,D)(k_1+1)}
{f(t,D)+k_1\left(1-b+b\frac{|D|}{\operatorname{avgdl}}\right)}
$$

where $f(t,D)$ is the frequency of term $t$ in document $D$, $|D|$ is the document length, $\operatorname{avgdl}$ is the average document length, and $k_1$ and $b$ control term-frequency saturation and document-length normalization, respectively.

BM25 was implemented using Pyserini and Lucene, with $k_1=1.5$ and $b=0.5$ selected as parameters.

**Query Likelihood with Dirichlet smoothing (QLD)** follows a language-modeling approach to information retrieval. It estimates the probability of generating a query from a document language model. Dirichlet smoothing incorporates collection-level term probabilities to address query terms that do not occur in individual documents.

The query likelihood score is:

$$
\operatorname{QLD}(Q,D)=
\sum_{t\in Q}
\log\left(
\frac{f(t,D)+\mu P(t\mid C)}
{|D|+\mu}
\right)
$$

where $f(t,D)$ is the term frequency in document $D$, $P(t\mid C)$ is the collection probability of term $t$, $|D|$ is the document length, and $\mu$ controls the smoothing strength.

QLD was implemented using the same Pyserini/Lucene index as BM25. The smoothing parameter was selected through a 13-value grid search on the training split, using nDCG@10 as the selection metric. The final configuration uses $\mu=750$.

### Dense Retrieval

For dense retrieval, we evaluated five pretrained sentence-embedding models: MiniLM, BGE-small, BGE-base, E5-base, and PubMedBERT. We ranked abstracts by the dot product of the claim and abstract embeddings. PubMedBERT uses unnormalized embeddings. For MiniLM, BGE-small, BGE-base, and E5-base, the embeddings are normalized and the dot product equals cosine similarity.

$$
\operatorname{sim}(q,d)=
\frac{\mathbf{q}\cdot\mathbf{d}}
{|\mathbf{q}||\mathbf{d}|}
$$

Abstract embeddings were generated once and stored in a reusable dense index, enabling efficient CPU-based experimentation. BGE-base achieved the strongest training performance and was selected for development evaluation and subsequent hybrid experiments.

### Hybrid Retrieval

Hybrid retrieval combines BM25 and BGE-base to exploit complementary lexical and semantic evidence. Two fusion strategies were evaluated.

**Reciprocal Rank Fusion (RRF)** combines document rankings without requiring retrieval scores to share a common scale:

$$
\operatorname{RRF}(d)=
\sum_{r\in R}
\frac{1}{k+\operatorname{rank}_r(d)}
$$

where $R$ represents the retrieval systems and $k$ is a ranking constant. The configuration selected uses $k=10$.

**Convex Combination (CC)** combines normalized retrieval scores using a weighted sum:

$$
S_{\operatorname{CC}}(d)=
0.25S_{\operatorname{BM25}}(d)
+
0.75S_{\operatorname{BGE}}(d)
$$

where both retrieval scores are min-max normalized. The configuration selected assigns 25% weight to BM25 and 75% to BGE-base.

Both methods use the top 100 candidates from each retriever and return up to 100 fused results. Configurations were selected using training data and held fixed during development evaluation. QLD was evaluated independently as a lexical baseline and was not included in hybrid fusion.

## Experimental Results

### Aggregate Retrieval Performance

Table 1 presents the development results for all five retrieval configurations. BM25 provides the strongest traditional lexical baseline, achieving nDCG@10 of 0.843, compared with 0.819 for QLD. Dense retrieval with BGE-base improves this score to 0.878, indicating that semantic representations help retrieve relevant abstracts that may use different terminology from the original claims.

**Table 1.** Development retrieval performance.

| Retrieval method | nDCG@10 | MAP@10 | Recall@10 |
|---|---:|---:|---:|
| QLD | 0.819 | 0.781 | 0.926 |
| BM25 | 0.843 | 0.808 | 0.937 |
| Dense (BGE-base) | 0.878 | *0.847* | 0.962 |
| Hybrid (RRF) | *0.879* | 0.841 | *0.981* |
| **Hybrid (CC)** | **0.895** | **0.863** | **0.983** |

BM25 outperforms QLD across all three metrics, indicating that the selected BM25 configuration provides a stronger lexical baseline for this dataset. Nevertheless, QLD remains a useful comparison as it represents an alternative probabilistic approach to lexical retrieval.

Both hybrid approaches increase Recall@10 compared to either the lexical or dense retrievers alone, indicating that integrating lexical and semantic evidence improves the retrieval of relevant abstracts within the top results. However, a closer comparison reveals differences in their ability to rank relevant documents highly. Specifically, RRF achieves an nDCG@10 of 0.879 and a MAP@10 of 0.841, with its MAP@10 score slightly below that of BGE-base. This suggests that while RRF is effective in bringing more relevant documents into the top ranks, it may not consistently place the most relevant items at the very top. In contrast, CC attains the highest scores across all three primary metrics: nDCG@10 of 0.895, MAP@10 of 0.863, and Recall@10 of 0.983. This demonstrates not only superior overall ranking effectiveness but also a stronger balance between retrieving relevant evidence and accurately prioritizing it in the ranking. These results indicate that, although both fusion strategies enhance recall, the weighted score fusion employed by CC leads to more effective ranking of relevant scientific evidence than rank-based fusion alone.

Compared with BM25, CC improves nDCG@10 by 0.053, MAP@10 by 0.055, and Recall@10 by 0.046. Compared with BGE-base, the corresponding improvements are 0.017, 0.016, and 0.021. These results demonstrate that combining lexical and semantic retrieval enhances scientific evidence retrieval beyond either approach alone. Among the evaluated configurations, weighted score fusion is more effective overall than rank fusion.

### Claim-Level Analysis

To examine differences between retrieval approaches, development performance was analyzed across claims exhibiting varying lexical characteristics. The subgroup analysis remains exploratory and employs predefined heuristics; the resulting categories are not mutually exclusive.

**Table 2.** nDCG@10 scores by claim subgroup.

| Claim subgroup | Claims (n) | QLD | BM25 | Dense (BGE-base) | Hybrid (CC) | Hybrid (RRF) |
|---|---:|---:|---:|---:|---:|---:|
| Has negation | 17 | 0.853 | **0.882** | 0.860 | *0.878* | 0.867 |
| No negation | 171 | 0.816 | 0.839 | *0.880* | **0.897** | 0.880 |
| Has rare term | 65 | 0.927 | **0.944** | 0.904 | *0.932* | **0.944** |
| No rare term | 123 | 0.762 | 0.789 | *0.864* | **0.876** | 0.844 |
| High word overlap | 90 | 0.952 | 0.970 | 0.949 | **0.978** | *0.976* |
| Low word overlap | 98 | 0.697 | 0.725 | *0.813* | **0.820** | 0.789 |

The most pronounced difference is observed in claims exhibiting low lexical overlap with their relevant abstracts. Among these 98 claims, BM25 achieves an nDCG@10 of 0.725, while BGE-base attains 0.813. CC further improves performance to 0.820, and RRF achieves 0.789. QLD records the lowest score at 0.697. These results support the expectation that semantic representations address terminology mismatches, and that hybrid fusion retains this advantage while incorporating lexical evidence.

For the 90 high-overlap claims, BM25 demonstrates strong performance, achieving an nDCG@10 of 0.970. Dense retrieval attains 0.949, while CC and RRF achieve 0.978 and 0.976, respectively. QLD records 0.952. These findings indicate that lexical matching remains valuable when claims and abstracts share terminology, and that hybrid retrieval preserves this strength.

Rare-term analysis provides additional insight into retrieval effectiveness based on terminology specificity. Among the 65 claims identified as containing rare terms, defined as content words appearing in five or fewer corpus documents, BM25 yields the highest nDCG@10 score of 0.944, demonstrating strong lexical matching performance with highly specific terms. RRF also achieves 0.944, while CC and BGE-base reach 0.932 and 0.904, respectively. QLD attains 0.927. In contrast, for the 123 claims without flagged rare terms, CC surpasses other methods with an nDCG@10 of 0.876, while BM25 and BGE-base achieve 0.789 and 0.864, respectively, and QLD achieves 0.762. This pattern demonstrates that lexical retrieval methods such as BM25 are particularly effective when claims include distinctive or rare terminology that can be matched directly. In the absence of such terms, hybrid retrieval methods like CC provide greater benefit by integrating semantic signals to enhance retrieval beyond what lexical matching alone can achieve.

The rare-term classification relies on whether an alphabetic content word of at least four characters appears in one to five corpus documents. Manual review of ten sampled claims revealed limitations in this heuristic, including identifiers such as CK-666 that tokenization and spelling differences prevented from being detected. Therefore, the subgroup results should be interpreted as descriptive evidence rather than definitive conclusions regarding the role of rare scientific terminology.

The negation subgroup further underscores the need for cautious interpretation. BM25 achieves the highest nDCG@10 among claims containing negation (0.882), followed by CC (0.878), RRF (0.867), BGE-base (0.860), and QLD (0.853). However, this subgroup includes only 17 claims, which limits the strength of conclusions that can be drawn from these differences.

### Qualitative Retrieval Examples

Individual retrieval examples further illustrate the complementary behavior of the methods. For claim 619, which concerns the relationship between increased vessel density and chemotherapy effectiveness, BM25 and BGE-base ranked the relevant abstract fourteenth and thirteenth, respectively. Both hybrid methods moved it to eighth place, demonstrating that combining moderate rankings from individual retrievers can improve evidence placement.

For claim 431, which addresses the role of FoxO3a activation in neuronal death, BGE-base ranked the relevant abstract fourth, while BM25 did not retrieve it within its top 100 candidates. CC ranked it seventh, compared with twelfth for RRF. This example demonstrates that hybrid retrieval can preserve relevant documents identified by one retriever even when the other fails to retrieve them.

These examples highlight specific cases in which hybrid retrieval methods alter the placement of relevant abstracts compared to individual retrievers, illustrating mechanisms by which hybrid approaches may enhance retrieval effectiveness. However, these individual cases should be interpreted with caution, as they do not capture the full variability and overall trends observed in the larger dataset. Comprehensive assessments of retrieval performance and method comparison rely on aggregate and subgroup analyses, which provide a more robust basis for identifying systematic patterns in retrieval outcomes.

## Discussion

The experiments demonstrate complementary strengths across lexical, semantic, and hybrid retrieval approaches. Among traditional lexical methods, BM25 outperforms QLD across all three primary development metrics, establishing it as the stronger lexical baseline under the selected configurations. Its performance is especially strong for claims with distinctive terminology and high lexical overlap.

Dense retrieval with BGE-base improves performance when lexical overlap is limited, indicating that semantic representations help identify relevant abstracts despite differences in terminology. This advantage is also evident in the low-overlap subgroup, where BGE-base substantially outperforms both lexical methods.

Hybrid retrieval achieves the strongest overall development performance. CC improves nDCG@10, MAP@10, and Recall@10 over both individual retrievers, while maintaining strong results across high- and low-overlap claims. RRF improves recall but does not consistently enhance ranking effectiveness over dense retrieval alone. These findings indicate that combining lexical and semantic scores can provide a more balanced ranking than either approach independently.

The implementation supports this comparison through shared data abstractions, reusable indexes, separate retrieval components, and a unified evaluation workflow. Precomputed embeddings reduce repeated corpus encoding, while independent experiment scripts enable consistent evaluation of retrieval configurations.

Model configurations were selected using the training split, and the development split was reserved for evaluation and subgroup analysis. The training experiments showed a similar trend, with hybrid retrieval achieving the strongest performance. Although we did not test the differences among these five development runs for statistical significance, the consistent improvements across splits and several subgroups support the observed advantage of hybrid retrieval. Small differences between individual metrics should nevertheless be interpreted cautiously.

## Conclusion and Next Steps

Among the evaluated configurations, hybrid retrieval using Convex Combination achieves the strongest development performance, with nDCG@10 of 0.895, MAP@10 of 0.863, and Recall@10 of 0.983. The comparison also demonstrates that BM25 outperforms QLD under the selected configurations, while dense retrieval offers advantages for claims with limited lexical overlap.

These findings support the use of hybrid retrieval to combine complementary lexical and semantic signals for scientific evidence search. The implemented system provides a modular, reproducible workflow for preparing the dataset, building indexes, running retrieval methods, combining rankings, and evaluating results.

As an additional prototype, an LLM-based SciFact verifier was developed using retrieval-augmented generation with the Hybrid CC retriever. The verifier classifies claim-abstract pairs as SUPPORT, CONTRADICT, or NEI and provides an explanation based on retrieved evidence. This extension demonstrates how the retrieval component can support downstream evidence assessment; however, it was not included in the quantitative retrieval evaluation.

Although the project evaluation is complete, future research could pursue several novel directions beyond the current scope. For example, investigating adaptive hybrid retrieval models that dynamically adjust the weighting of lexical and semantic signals based on claim characteristics could reveal new avenues for performance gains. Additionally, incorporating user interaction data or contextual feedback may enhance retrieval relevance in practical applications. Integrating knowledge graphs or external scientific ontologies might further improve retrieval performance, particularly for complex biomedical claims. Finally, developing automated approaches to detect and handle claims with ambiguous language or emerging scientific terminology could address limitations observed in the present analysis. These extensions could broaden the applicability and impact of hybrid scientific evidence retrieval systems.
