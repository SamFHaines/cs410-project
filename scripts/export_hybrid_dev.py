"""Export the two CS 410 hybrid dev rankings as top-100 TREC runs."""

import argparse
import json
from contextlib import closing
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from pyserini.pyclass import autoclass
from sentence_transformers import SentenceTransformer

from scifact_search.dataset import SciFactDataset
from scifact_search.dense_indexing import build_dense_index, library_versions
from scifact_search.models import SearchHit
from scifact_search.retrieval.dense import DenseRetriever
from scifact_search.retrieval.encoders import get_encoder_config
from scifact_search.retrieval.hybrid import HybridRetriever
from scifact_search.runs import write_trec_run

BM25_SETTINGS = {"k1": 1.5, "b": 0.5}
FUSION_SETTINGS = {
    "rrf": {"rrf_k": 10},
    "cc": {"cc_alpha": 0.75},
}
DEPTH = 100
BGE_REVISION = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"


class CandidateList:
    """Present one base ranking to each fusion method."""

    def __init__(self, hits):
        self.hits = hits

    def search(self, query, *, top_k=10):
        return self.hits[:top_k]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bm25-index", type=Path, default=Path("indexes/bm25"))
    parser.add_argument(
        "--dense-index-root", type=Path, default=Path("indexes/dense-cpu")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()

    dataset = SciFactDataset()
    eligible = set(dataset.evaluation_query_ids("dev"))
    queries = [
        query for query in dataset.iter_queries("dev") if query.query_id in eligible
    ]
    if len(queries) != 188:
        raise ValueError(f"Expected 188 judged dev claims, found {len(queries)}.")

    collection = Path("data/prepared/scifact/collection/corpus.jsonl")
    collection_sha256 = sha256(collection.read_bytes()).hexdigest()
    bm25_manifest = json.loads((args.bm25_index / "bm25-index.json").read_text())
    if bm25_manifest["collection_sha256"] != collection_sha256:
        raise ValueError("Rebuild the BM25 index from the prepared SciFact collection.")

    config = get_encoder_config("bge-base")
    model = SentenceTransformer(config.model_id, revision=BGE_REVISION, device="cpu")
    model.max_seq_length = config.max_seq_length
    dense_index = args.dense_index_root / config.name
    build_dense_index(collection, dense_index, config, model=model, show_progress=True)

    rankings = {method: {} for method in FUSION_SETTINGS}
    # This is the same local Anserini engine used by BM25Retriever.
    searcher = autoclass("io.anserini.search.SimpleSearcher")
    with (
        closing(searcher(str(args.bm25_index))) as bm25,
        DenseRetriever(
            dense_index, dataset.abstracts, config=config, model=model
        ) as dense,
    ):
        bm25.set_bm25(BM25_SETTINGS["k1"], BM25_SETTINGS["b"])
        if bm25.get_total_num_docs() != len(dataset.abstracts):
            raise ValueError(
                "BM25 index and SciFact corpus have different document counts."
            )
        if dense.manifest["device"] != "cpu":
            raise ValueError("Use a dedicated CPU dense index directory.")
        dense_lists = dense.batch_search([query.text for query in queries], top_k=DEPTH)
        for query, dense_hits in zip(queries, dense_lists, strict=True):
            lexical = CandidateList(
                [
                    SearchHit(dataset.abstracts[str(hit.docid)], float(hit.score))
                    for hit in bm25.search(query.text, DEPTH)
                ]
            )
            semantic = CandidateList(dense_hits)
            for method, settings in FUSION_SETTINGS.items():
                hybrid = HybridRetriever(
                    lexical, semantic, method=method, candidate_k=DEPTH, **settings
                )
                hits = hybrid.search(query.text, top_k=DEPTH)
                if len(hits) != DEPTH:
                    raise ValueError(
                        f"{method} returned {len(hits)} results for claim {query.query_id}."
                    )
                rankings[method][query.query_id] = hits

        common_metadata = {
            "split": "dev",
            "top_k": DEPTH,
            "candidate_k": DEPTH,
            "num_queries": len(queries),
            "collection_sha256": collection_sha256,
            "bm25": {**BM25_SETTINGS, "pyserini_version": version("pyserini")},
            "dense_model_revision": BGE_REVISION,
            "query_device": dense.device,
            "query_batch_size": 32,
            "versions": library_versions(),
            "index": dense.manifest,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }

    for method, ranked in rankings.items():
        run_tag = f"hybrid-{method}"
        file = args.output_dir / f"{run_tag}-dev.trec"
        metadata = {
            **common_metadata,
            "method": method,
            "run_tag": run_tag,
            **FUSION_SETTINGS[method],
        }
        lines = write_trec_run(ranked, file, run_tag=run_tag, metadata=metadata)
        print(f"Wrote {lines} rows for {len(ranked)} dev claims to {file}", flush=True)


if __name__ == "__main__":
    main()
