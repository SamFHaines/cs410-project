# CS410-Project

## Project Title
Scientific Evidence Retrieval: Comparing Lexical, Semantic, and Hybrid Retrieval Approaches

## Project Keywords

#information-retrieval, #scientific-literature, #semantic-search, #evidence-retrieval, #hybrid-retrieval #project #proposal

## Project Description

Scientific literature contains a large amount of information that can be difficult to retrieve using traditional keyword-based search. In particular, a scientific claim may use terminology that differs from the terminology used in relevant evidence, making purely lexical retrieval methods less effective. This project will investigate approaches for retrieving scientific evidence relevant to a given claim.

We plan to use the SciFact benchmark (https://github.com/allenai/scifact), which contains scientific claims, scientific abstracts, and expert relevance judgments. We will first establish a classical lexical retrieval baseline and then investigate semantic retrieval approaches using pretrained models. We will also investigate methods for combining or improving these approaches, such as score/rank fusion or reranking. The specific algorithms and models will be selected after evaluating their open-source availability, computational requirements, and suitability for our team and project timeline.

We will evaluate retrieval effectiveness using standard information-retrieval metrics such as nDCG@10, MAP@10, and Recall@10, along with additional metrics where appropriate. We will analyze cases where different retrieval approaches succeed or fail to understand their strengths and limitations. Finally, we will develop a lightweight interactive demonstration that allows users to enter a scientific claim and inspect the retrieved evidence, while keeping the primary evaluation independent and reproducible.


# Environment

Python 3.12.13

```bash
pip install -r requirements.txt
```
