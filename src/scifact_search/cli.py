from pathlib import Path
from types import MappingProxyType
from typing import Any


def _parse_args(argv=None) -> dict[str, Any]:
    from argparse import ArgumentParser
    parser = ArgumentParser()
    action_parser = parser.add_subparsers(dest="action", required=True)

    prepare_action_parser = action_parser.add_parser("prepare")
    prepare_action_parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/scifact"))
    prepare_action_parser.add_argument(
        "--output-dir", type=Path, default=Path("data/prepared/scifact")
    )

    index_parser = action_parser.add_parser("index-bm25")
    index_parser.add_argument("--collection-file", type=Path,
                              default=Path("data/prepared/scifact/collection/corpus.jsonl"))
    index_parser.add_argument("--index-dir", type=Path, default=Path("indexes/bm25"))

    search_parser = action_parser.add_parser("search-bm25")
    search_parser.add_argument("--query", required=True)
    search_parser.add_argument("--top-k", type=int, default=10)
    search_parser.add_argument("--index-dir", type=Path, default=Path("indexes/bm25"))
    search_parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/scifact"))
    search_parser.add_argument("--k1", type=float, default=0.9)
    search_parser.add_argument("--b", type=float, default=0.4)

    qld_parser = action_parser.add_parser("search-qld")
    qld_parser.add_argument("--query", required=True)
    qld_parser.add_argument("--top-k", type=int, default=10)
    qld_parser.add_argument("--index-dir", type=Path, default=Path("indexes/bm25"))
    qld_parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/scifact"))
    qld_parser.add_argument("--mu", type=float, default=1000.0)

    args = parser.parse_args(argv)
    return vars(args)


def _main_prepare(raw_dir: Path, output_dir: Path, **kwargs) -> None:
    from .dataset import SciFactDataset

    dataset = SciFactDataset(raw_dir)
    dataset.prepare(output_dir)

    print(f"Successfully processed {len(dataset.abstracts)} documents!")
    print()

    print(
        f"{'Split':<5}   {'Queries':<7}   {'Positive Pairs':<14}   "
        f"{'Eligible':<8}   {'Excluded':<8}"
    )
    for split in sorted(dataset.claims.keys()):
        print(f"{split:<5}", end="   ")
        print(f"{len(dataset.claims[split]):<7}", end="   ")
        if split == "test":
            print(f"{'--':<14}   {'--':<8}   {'--':<8}")
            continue
        print(f"{sum(len(x) for x in dataset.qrels(split).values()):<14}", end="   ")
        print(f"{len(dataset.evaluation_query_ids(split)):<8}", end="   ")
        print(f"{len(dataset.claims[split]) - len(dataset.evaluation_query_ids(split)):<8}")

    print()
    print(f"Output stored at: {str(output_dir)}")


def _main_index_bm25(collection_file: Path, index_dir: Path, **kwargs) -> None:
    from .lucene_indexing import build_index

    print(f"Index ready: {build_index(collection_file, index_dir)}")


def _main_search_bm25(raw_dir: Path, index_dir: Path, query: str, top_k: int,
                      k1: float, b: float, **kwargs) -> None:
    from .dataset import SciFactDataset
    from .retrieval.bm25 import BM25Retriever

    dataset = SciFactDataset(raw_dir)
    with BM25Retriever(index_dir, dataset.abstracts, k1=k1, b=b) as retriever:
        hits = retriever.search(query, top_k=top_k)

    _print_search_results(query, hits)


def _main_search_qld(raw_dir: Path, index_dir: Path, query: str, top_k: int,
                     mu: float, **kwargs) -> None:
    from .dataset import SciFactDataset
    from .retrieval.qld import QLDRetriever

    dataset = SciFactDataset(raw_dir)
    with QLDRetriever(index_dir, dataset.abstracts, mu=mu) as retriever:
        hits = retriever.search(query, top_k=top_k)

    _print_search_results(query, hits)


def _print_search_results(query, hits) -> None:
    import json

    print(json.dumps({
        "query": query,
        "hits": [{"rank": rank, "doc_id": hit.abstract.doc_id,
                  "title": hit.abstract.title,
                  "abstract": " ".join(s.text for s in hit.abstract.sentences),
                  "score": hit.score}
                 for rank, hit in enumerate(hits, start=1)],
    }, ensure_ascii=False, indent=2))


ACTION_FUNCTIONS = MappingProxyType({
    "prepare": _main_prepare,
    "index-bm25": _main_index_bm25,
    "search-bm25": _main_search_bm25,
    "search-qld": _main_search_qld,
})


def main(argv=None) -> int:
    import sys
    args = _parse_args(argv)
    try:
        ACTION_FUNCTIONS[args["action"]](**args)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
