"""Run the verifier on a SciFact claim and print the UI-ready result as JSON."""

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

from dotenv import dotenv_values
from openai import OpenAI, OpenAIError

from scifact_search.dataset import SciFactDataset
from scifact_search.llm_fact_check import verify_claim
from scifact_search.retrieval.bm25 import BM25Retriever
from scifact_search.retrieval.dense import open_dense_retriever
from scifact_search.retrieval.hybrid import HybridRetriever


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bm25-index", type=Path, default=Path("indexes/bm25"))
    parser.add_argument("--dense-index-root", type=Path, default=Path("indexes/dense"))
    parser.add_argument("--model", default="gpt-6.1-terra")
    args = parser.parse_args()
    key = os.environ.get("OPENAI_API_KEY") or dotenv_values(".env").get("OPENAI_API_KEY")
    if not key:
        parser.error("Set OPENAI_API_KEY in your environment or the repository's .env file.")

    dataset = SciFactDataset()
    claim = dataset.claims["train"]["1333"].text
    collection = Path("data/prepared/scifact/collection/corpus.jsonl")
    try:
        with (
            BM25Retriever(args.bm25_index, dataset.abstracts, k1=1.5, b=0.5) as bm25,
            open_dense_retriever(
                collection, args.dense_index_root, dataset.abstracts, "bge-base"
            ) as dense,
            OpenAI(
                api_key=key, base_url="https://api.openai.com/v1", timeout=120, max_retries=0
            ) as client,
        ):
            hybrid = HybridRetriever(bm25, dense, method="cc", cc_alpha=0.75, candidate_k=100)
            result = verify_claim(claim, hybrid, client, args.model, top_k=3, effort="low")
    except OpenAIError as error:
        status = getattr(error, "status_code", "unavailable")
        print(
            f"OpenAI verifier request failed: {type(error).__name__} (HTTP {status}).",
            file=sys.stderr,
        )
        return 1

    for row in result["results"]:
        row["abstract"] = asdict(row["abstract"])
        assessment = row["assessment"]
        if assessment is not None:
            assessment["evidence"] = [asdict(sentence) for sentence in assessment["evidence"]]
    output = {"claim_id": "1333", "split": "train", "model": args.model, **result}
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
