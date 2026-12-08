from collections.abc import Iterable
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
    index_parser.add_argument(
        "--collection-file",
        type=Path,
        default=Path("data/prepared/scifact/collection/corpus.jsonl"),
    )
    index_parser.add_argument("--index-dir", type=Path, default=Path("indexes/bm25"))
    index_parser.add_argument("--reuse-existing", action="store_true")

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

    from .retrieval.encoders import ALL_CONFIGS, DEVICES

    def positive_int(value: str) -> int:
        from argparse import ArgumentTypeError

        try:
            number = int(value)
        except ValueError:
            raise ArgumentTypeError(f"expected a positive integer, got {value!r}") from None
        if number < 1:
            raise ArgumentTypeError(f"expected a positive integer, got {value!r}")
        return number

    def add_dense_arguments(dense_parser):
        dense_parser.add_argument(
            "--model", dest="model_name", required=True, choices=sorted(ALL_CONFIGS)
        )
        dense_parser.add_argument(
            "--collection-file",
            type=Path,
            default=Path("data/prepared/scifact/collection/corpus.jsonl"),
        )
        dense_parser.add_argument("--index-root", type=Path, default=Path("indexes/dense"))
        dense_parser.add_argument("--batch-size", type=positive_int, default=32)
        dense_parser.add_argument("--device", choices=DEVICES, default=None)

    index_dense_parser = action_parser.add_parser("index-dense")
    add_dense_arguments(index_dense_parser)
    index_dense_parser.add_argument("--force", action="store_true")

    search_dense_parser = action_parser.add_parser("search-dense")
    add_dense_arguments(search_dense_parser)
    search_dense_parser.add_argument("--query", required=True)
    search_dense_parser.add_argument("--top-k", type=positive_int, default=10)
    search_dense_parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/scifact"))

    label_parser = action_parser.add_parser("label-claims")
    label_parser.add_argument("--split", required=True, choices=("train", "dev"))
    label_parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/scifact"))
    label_parser.add_argument(
        "--output", type=Path, default=None, help="Default: results/claim_types_<split>.csv"
    )

    run_dense_parser = action_parser.add_parser("run-dense")
    add_dense_arguments(run_dense_parser)
    run_dense_parser.add_argument("--split", required=True, choices=("train", "dev", "test"))
    run_dense_parser.add_argument("--top-k", type=positive_int, default=100)
    run_dense_parser.add_argument(
        "--output", type=Path, default=None, help="Default: runs/dense-<model>-<split>.trec"
    )
    run_dense_parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/scifact"))

    run_split_parser = action_parser.add_parser("run-dense-split")
    add_dense_arguments(run_split_parser)
    run_split_parser.add_argument("--split", required=True, choices=("train", "dev", "test"))
    run_split_parser.add_argument("--mode", required=True, choices=("long", "long-head", "all"))
    run_split_parser.add_argument("--window", type=positive_int, required=True)
    run_split_parser.add_argument("--top-k", type=positive_int, default=100)
    run_split_parser.add_argument(
        "--passage-root", type=Path, default=Path("indexes/dense-passages")
    )
    run_split_parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/scifact"))
    run_split_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Default: runs/dense-<model>-<mode>-w<window>-<split>.trec",
    )

    compare_parser = action_parser.add_parser("compare-long-abstracts")
    compare_parser.add_argument("--split", required=True, choices=("train", "dev"))
    compare_parser.add_argument("--baseline", type=Path, required=True)
    compare_parser.add_argument("--runs", type=Path, nargs="+", required=True)
    compare_parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/scifact"))
    compare_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Default: results/long-abstracts/compare_<baseline>.csv",
    )

    sample_parser = action_parser.add_parser("sample-claim-labels")
    sample_parser.add_argument("--split", required=True, choices=("train", "dev"))
    sample_parser.add_argument("--n", type=positive_int, default=40)
    sample_parser.add_argument("--min-each", type=positive_int, default=5)
    sample_parser.add_argument("--seed", type=int, default=0)
    sample_parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/scifact"))
    sample_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Default: results/label-check/claim_label_sample_<split>.csv",
    )

    run_bm25_parser = action_parser.add_parser("run-bm25")
    run_bm25_parser.add_argument("--split", required=True, choices=("train", "dev", "test"))
    run_bm25_parser.add_argument("--top-k", type=positive_int, default=100)
    run_bm25_parser.add_argument("--k1", type=float, default=0.9)
    run_bm25_parser.add_argument("--b", type=float, default=0.4)
    run_bm25_parser.add_argument("--index-dir", type=Path, default=Path("indexes/bm25"))
    run_bm25_parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/scifact"))
    run_bm25_parser.add_argument(
        "--output", type=Path, default=None, help="Default: runs/bm25-<split>.trec"
    )

    run_qld_parser = action_parser.add_parser("run-qld")
    run_qld_parser.add_argument("--split", required=True, choices=("train", "dev", "test"))
    run_qld_parser.add_argument("--top-k", type=positive_int, default=100)
    run_qld_parser.add_argument("--mu", type=float, default=1000.0)
    run_qld_parser.add_argument("--index-dir", type=Path, default=Path("indexes/bm25"))
    run_qld_parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/scifact"))
    run_qld_parser.add_argument(
        "--output", type=Path, default=None, help="Default: runs/qld-<split>.trec"
    )

    from .qld_experiments import DEFAULT_MU_VALUES

    tune_qld_parser = action_parser.add_parser("tune-qld")
    tune_qld_parser.add_argument("--mu-values", type=float, nargs="+", default=DEFAULT_MU_VALUES)
    tune_qld_parser.add_argument("--index-dir", type=Path, default=Path("indexes/bm25"))
    tune_qld_parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/scifact"))
    tune_qld_parser.add_argument("--output-dir", type=Path, default=Path("results/qld-tuning"))

    evaluate_parser = action_parser.add_parser("evaluate")
    evaluate_parser.add_argument("--split", required=True, choices=("train", "dev"))
    evaluate_parser.add_argument("--runs", type=Path, nargs="+", required=True)
    evaluate_parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/scifact"))
    evaluate_parser.add_argument("--output-dir", type=Path, default=Path("results"))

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


def _main_index_bm25(
    collection_file: Path, index_dir: Path, reuse_existing: bool, **kwargs
) -> None:
    from .lucene_indexing import build_index

    print(f"Index ready: {build_index(collection_file, index_dir, reuse_existing=reuse_existing)}")


def _main_search_bm25(
    raw_dir: Path, index_dir: Path, query: str, top_k: int, k1: float, b: float, **kwargs
) -> None:
    from .dataset import SciFactDataset
    from .retrieval.bm25 import BM25Retriever

    dataset = SciFactDataset(raw_dir)
    with BM25Retriever(index_dir, dataset.abstracts, k1=k1, b=b) as retriever:
        hits = retriever.search(query, top_k=top_k)

    _print_hits(query, hits)


def _main_search_qld(
    raw_dir: Path, index_dir: Path, query: str, top_k: int, mu: float, **kwargs
) -> None:
    from .dataset import SciFactDataset
    from .retrieval.qld import QLDRetriever

    dataset = SciFactDataset(raw_dir)
    with QLDRetriever(index_dir, dataset.abstracts, mu=mu) as retriever:
        hits = retriever.search(query, top_k=top_k)

    _print_hits(query, hits)


def _print_hits(query: str, hits) -> None:
    import json

    print(
        json.dumps(
            {
                "query": query,
                "hits": [
                    {
                        "rank": rank,
                        "doc_id": hit.abstract.doc_id,
                        "title": hit.abstract.title,
                        "abstract": " ".join(s.text for s in hit.abstract.sentences),
                        "score": hit.score,
                    }
                    for rank, hit in enumerate(hits, start=1)
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def _main_index_dense(
    model_name: str,
    collection_file: Path,
    index_root: Path,
    batch_size: int,
    device: str | None,
    force: bool,
    **kwargs,
) -> None:
    from .dense_indexing import build_dense_index
    from .retrieval.encoders import get_encoder_config

    config = get_encoder_config(model_name)
    index_dir, rebuilt = build_dense_index(
        collection_file,
        index_root / config.name,
        config,
        device=device,
        batch_size=batch_size,
        force=force,
        show_progress=True,
    )
    print(f"{'Index built' if rebuilt else 'Index already up to date'}: {index_dir}")


def _main_search_dense(
    model_name: str,
    query: str,
    top_k: int,
    raw_dir: Path,
    collection_file: Path,
    index_root: Path,
    batch_size: int,
    device: str | None,
    **kwargs,
) -> None:
    from .dataset import SciFactDataset
    from .retrieval.dense import open_dense_retriever

    dataset = SciFactDataset(raw_dir)
    with open_dense_retriever(
        collection_file,
        index_root,
        dataset.abstracts,
        model_name,
        device=device,
        batch_size=batch_size,
        show_progress=True,
    ) as retriever:
        hits = retriever.search(query, top_k=top_k)

    _print_hits(query, hits)


def _main_run_dense(
    model_name: str,
    split: str,
    top_k: int,
    output: Path | None,
    raw_dir: Path,
    collection_file: Path,
    index_root: Path,
    batch_size: int,
    device: str | None,
    **kwargs,
) -> None:
    from datetime import datetime, timezone

    from .dataset import SciFactDataset
    from .dense_indexing import library_versions
    from .retrieval.dense import open_dense_retriever
    from .runs import write_trec_run

    run_tag = f"dense-{model_name}"
    output = output or Path("runs") / f"{run_tag}-{split}.trec"
    dataset = SciFactDataset(raw_dir)
    queries = list(dataset.iter_queries(split))

    with open_dense_retriever(
        collection_file,
        index_root,
        dataset.abstracts,
        model_name,
        device=device,
        batch_size=batch_size,
        show_progress=True,
    ) as retriever:
        hits = retriever.batch_search([q.text for q in queries], top_k=top_k, batch_size=batch_size)
        metadata = {
            "run_tag": run_tag,
            "split": split,
            "top_k": top_k,
            "num_queries": len(queries),
            "query_device": retriever.device,
            "query_batch_size": batch_size,
            "versions": library_versions(),
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "index": retriever.manifest,
        }

    lines = write_trec_run(
        {q.query_id: h for q, h in zip(queries, hits)}, output, run_tag=run_tag, metadata=metadata
    )
    print(f"Wrote {lines} results for {len(queries)} {split} claims to {output}")


def _main_run_dense_split(
    model_name: str,
    split: str,
    mode: str,
    window: int,
    top_k: int,
    output: Path | None,
    raw_dir: Path,
    collection_file: Path,
    index_root: Path,
    passage_root: Path,
    batch_size: int,
    device: str | None,
    **kwargs,
) -> None:
    from datetime import datetime, timezone

    from .dataset import SciFactDataset
    from .dense_indexing import library_versions
    from .long_abstracts import open_passage_retriever
    from .runs import write_trec_run

    run_tag = f"dense-{model_name}-{mode}-w{window}"
    output = output or Path("runs") / f"{run_tag}-{split}.trec"
    dataset = SciFactDataset(raw_dir)
    queries = list(dataset.iter_queries(split))

    retriever, points = open_passage_retriever(
        collection_file,
        index_root,
        passage_root,
        dataset.abstracts,
        model_name,
        mode=mode,
        window=window,
        device=device,
        batch_size=batch_size,
        show_progress=True,
    )
    with retriever:
        hits = retriever.batch_search([q.text for q in queries], top_k=top_k, batch_size=batch_size)
        metadata = {
            "run_tag": run_tag,
            "split": split,
            "mode": mode,
            "window": window,
            "top_k": top_k,
            "num_queries": len(queries),
            "num_units": retriever.num_units,
            "num_split_documents": retriever.num_split_documents,
            "query_device": retriever.whole.device,
            "query_batch_size": batch_size,
            "versions": library_versions(),
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "index": retriever.whole.manifest,
            "passage_index": retriever.passage_manifest,
            "truncation_points": points,
        }

    lines = write_trec_run(
        {q.query_id: h for q, h in zip(queries, hits)}, output, run_tag=run_tag, metadata=metadata
    )
    print(
        f"{len(points)} abstracts are truncated; {retriever.num_split_documents} abstracts "
        f"are scored by passages ({retriever.num_units} scoring units in total)"
    )
    print(f"Wrote {lines} results for {len(queries)} {split} claims to {output}")


def _main_compare_long_abstracts(
    split: str, baseline: Path, runs: list[Path], raw_dir: Path, output: Path | None, **kwargs
) -> None:
    from .dataset import SciFactDataset
    from .long_abstracts import compare_runs, write_comparison

    output = output or (
        Path("results") / "long-abstracts" / f"compare_{baseline.name.removesuffix('.trec')}.csv"
    )
    rows = compare_runs(baseline, runs, SciFactDataset(raw_dir), split)
    write_comparison(rows, output)

    print(f"nDCG@10 against {baseline.name}")
    print(
        f"{'run':<34} {'subset':<23} {'n':>4} {'base':>6} {'run':>6} {'diff':>7} "
        f"{'W/T/L':>10} {'p':>6}"
    )
    for r in rows:
        wtl = f"{r['wins']}/{r['ties']}/{r['losses']}"
        print(
            f"{r['run']:<34} {r['subset']:<23} {r['num_claims']:>4} {r['baseline_ndcg10']:>6.3f} "
            f"{r['run_ndcg10']:>6.3f} {r['diff']:>+7.3f} {wtl:>10} {r['sign_test_p']:>6.3f}"
        )
    print(f"\nWrote {output}")


def _main_sample_claim_labels(
    split: str, n: int, min_each: int, seed: int, raw_dir: Path, output: Path | None, **kwargs
) -> None:
    from .claim_types import label_claims, write_label_sample
    from .dataset import SciFactDataset

    output = output or Path("results") / "label-check" / f"claim_label_sample_{split}.csv"
    dataset = SciFactDataset(raw_dir)
    rows, _ = label_claims(dataset, split)
    counts = write_label_sample(
        rows, dataset.claims[split], output, n=n, min_each=min_each, seed=seed
    )
    print(f"Wrote {n} {split} claims to {output}")
    for column, (positives, negatives) in counts.items():
        print(f"  {column:<22} {positives:>3} positive {negatives:>3} negative")


def _main_run_bm25(
    split: str,
    top_k: int,
    k1: float,
    b: float,
    index_dir: Path,
    raw_dir: Path,
    output: Path | None,
    **kwargs,
) -> None:
    from datetime import datetime, timezone

    from .dataset import SciFactDataset
    from .retrieval.bm25 import BM25Retriever
    from .runs import write_trec_run

    output = output or Path("runs") / f"bm25-{split}.trec"
    dataset = SciFactDataset(raw_dir)
    queries = list(dataset.iter_queries(split))

    with BM25Retriever(index_dir, dataset.abstracts, k1=k1, b=b) as retriever:
        results = {q.query_id: retriever.search(q.text, top_k=top_k) for q in queries}

    metadata = {
        "run_tag": "bm25",
        "split": split,
        "top_k": top_k,
        "num_queries": len(queries),
        "k1": k1,
        "b": b,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    lines = write_trec_run(results, output, run_tag="bm25", metadata=metadata)
    print(f"Wrote {lines} results for {len(queries)} {split} claims to {output}")


def _main_run_qld(
    split: str, top_k: int, mu: float, index_dir: Path, raw_dir: Path, output: Path | None, **kwargs
) -> None:
    from .dataset import SciFactDataset
    from .qld_experiments import run_qld

    output = output or Path("runs") / f"qld-{split}.trec"
    run_qld(SciFactDataset(raw_dir), index_dir, output, split=split, mu=mu, top_k=top_k)
    print(f"Wrote QLD {split} results to {output}")


def _main_tune_qld(raw_dir: Path, index_dir: Path, output_dir: Path, mu_values, **kwargs) -> None:
    from .qld_experiments import tune_qld

    tune_qld(raw_dir, index_dir, output_dir, mu_values=mu_values)


def _main_evaluate(split: str, runs: list[Path], raw_dir: Path, output_dir: Path, **kwargs) -> None:
    from .dataset import SciFactDataset
    from .evaluation import (
        METRIC_NAMES,
        REQUIRED_DEPTH,
        evaluate_run,
        evaluation_qrels,
        write_evaluations,
    )

    qrels = evaluation_qrels(SciFactDataset(raw_dir), split)
    evaluations = [evaluate_run(run, qrels, split) for run in runs]
    summary_file, per_claim_file = write_evaluations(evaluations, split, output_dir)

    width = max(len(e.run_name) for e in evaluations)
    print(f"{'run':<{width}}  " + "  ".join(f"{name:>8}" for name in METRIC_NAMES))
    for e in evaluations:
        print(
            f"{e.run_name:<{width}}  "
            + "  ".join(f"{e.summary[name]:>8.4f}" for name in METRIC_NAMES)
        )
        if e.depth < REQUIRED_DEPTH:
            print(f"  warning: some claims have only {e.depth} results; R@100 is understated")
    print(f"\n{len(qrels)} judged {split} claims. Wrote {summary_file} and {per_claim_file}")


def _main_label_claims(split: str, raw_dir: Path, output: Path | None, **kwargs) -> None:
    from .claim_types import label_claims, write_claim_types
    from .dataset import SciFactDataset

    output = output or Path("results") / f"claim_types_{split}.csv"
    rows, cutoffs = label_claims(SciFactDataset(raw_dir), split)
    count = write_claim_types(rows, cutoffs, output)

    print(f"Wrote {count} {split} claims to {output}")
    for column in (
        "low_overlap",
        "has_negation",
        "has_number",
        "has_acronym_or_symbol",
        "has_rare_term",
        "has_specialized_name",
    ):
        print(f"  {column:<22} {sum(getattr(r, column) for r in rows):>4}")
    print(f"  {'short':<22} {sum(r.length_bucket == 'short' for r in rows):>4}")
    print(f"  {'CONTRADICT':<22} {sum(r.label == 'CONTRADICT' for r in rows):>4}")


ACTION_FUNCTIONS = MappingProxyType(
    {
        "prepare": _main_prepare,
        "index-bm25": _main_index_bm25,
        "search-bm25": _main_search_bm25,
        "search-qld": _main_search_qld,
        "index-dense": _main_index_dense,
        "search-dense": _main_search_dense,
        "run-dense": _main_run_dense,
        "label-claims": _main_label_claims,
        "run-bm25": _main_run_bm25,
        "run-qld": _main_run_qld,
        "tune-qld": _main_tune_qld,
        "run-dense-split": _main_run_dense_split,
        "compare-long-abstracts": _main_compare_long_abstracts,
        "sample-claim-labels": _main_sample_claim_labels,
        "evaluate": _main_evaluate,
    }
)


def main(argv: Iterable[str] | None = None) -> int:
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
