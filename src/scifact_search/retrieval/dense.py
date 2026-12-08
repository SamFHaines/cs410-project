from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..dense_indexing import (
    build_dense_index,
    fingerprint,
    load_dense_index,
    read_collection,
    texts_sha256,
)
from ..export import _render_document
from ..models import Abstract, SearchHit
from .base import Retriever
from .encoders import Encoder, EncoderConfig, encode_texts, get_encoder_config, load_encoder


def _check_top_k(top_k: int) -> None:
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k out of range")


def tie_ranks(doc_ids: Sequence[str]) -> np.ndarray:
    string_order = sorted(range(len(doc_ids)), key=lambda row: doc_ids[row])
    ranks = np.empty(len(doc_ids), dtype=np.int64)
    ranks[string_order] = np.arange(len(doc_ids))
    return ranks


def rank_rows(scores: np.ndarray, tie_rank: np.ndarray, k: int) -> np.ndarray:
    # Ties are broken by doc id descending (string order), as trec_eval does.
    return np.lexsort((-tie_rank, -scores))[:k]


class DenseRetriever(Retriever):
    def __init__(
        self,
        index_dir: Path,
        abstracts: Mapping[str, Abstract],
        *,
        config: EncoderConfig,
        model: Encoder | None = None,
        device: str | None = None,
    ):

        embeddings, doc_ids, manifest = load_dense_index(index_dir)

        if set(doc_ids) != abstracts.keys():
            raise ValueError("Index document ids differ from the supplied abstract metadata.")

        expected = fingerprint(config, manifest.get("texts_sha256"))
        changed = sorted(key for key, value in expected.items() if manifest.get(key) != value)
        if changed:
            raise ValueError(
                f"Dense index {index_dir} was built with different settings "
                f"({', '.join(changed)}). Run index-dense --model {config.name}."
            )
        rendered = ((doc_id, _render_document(abstracts[doc_id])) for doc_id in doc_ids)
        if texts_sha256(rendered) != manifest.get("texts_sha256"):
            raise ValueError(
                f"Dense index {index_dir} was built from different document text. "
                f"Re-run prepare, then index-dense --model {config.name}."
            )

        self._config = config
        self._abstracts = abstracts
        self._doc_ids = doc_ids
        self._manifest = manifest
        self._rows = {doc_id: row for row, doc_id in enumerate(doc_ids)}
        self._embeddings = embeddings.astype(np.float64)
        self._tie_rank = tie_ranks(doc_ids)
        self._query_cache: dict[str, np.ndarray] = {}
        self._closed = False
        self._model = model if model is not None else load_encoder(config, device)

    def search(self, query: str, *, top_k: int = 10) -> list[SearchHit]:
        return self.batch_search([query], top_k=top_k)[0]

    def batch_search(
        self, queries: Sequence[str], *, top_k: int = 10, batch_size: int = 32
    ) -> list[list[SearchHit]]:
        self._check_open()
        _check_top_k(top_k)
        if isinstance(queries, str):
            raise ValueError("batch_search expects a sequence of queries, not a single string.")
        queries = list(queries)

        self._encode_queries(queries, batch_size)
        k = min(top_k, len(self._doc_ids))
        results = []
        for query in queries:
            if not query.strip():
                results.append([])
                continue
            scores = self._scores(query)
            order = rank_rows(scores, self._tie_rank, k)
            results.append(
                [
                    SearchHit(
                        abstract=self._abstracts[self._doc_ids[row]], score=float(scores[row])
                    )
                    for row in order
                ]
            )
        return results

    def score_documents(self, query: str, doc_ids: Iterable[str]) -> dict[str, float]:
        self._check_open()
        if not query.strip():
            raise ValueError("Cannot score documents for a blank query.")
        doc_ids = list(doc_ids)
        unknown = [doc_id for doc_id in doc_ids if doc_id not in self._rows]
        if unknown:
            raise ValueError(f"Unknown document ids: {unknown[:10]}")

        self._encode_queries([query], batch_size=1)
        scores = self._scores(query)
        return {doc_id: float(scores[self._rows[doc_id]]) for doc_id in doc_ids}

    def query_embedding(self, query: str, batch_size: int = 32) -> np.ndarray:
        self._check_open()
        if not query.strip():
            raise ValueError("Cannot embed a blank query.")
        self._encode_queries([query], batch_size)
        return self._query_cache[query]

    def encode_queries(self, queries: Sequence[str], batch_size: int = 32) -> None:
        self._check_open()
        self._encode_queries(queries, batch_size)

    def _encode_queries(self, queries: Sequence[str], batch_size: int) -> None:
        pending = list(
            dict.fromkeys(
                query for query in queries if query.strip() and query not in self._query_cache
            )
        )
        if not pending:
            return
        embeddings = encode_texts(
            self._model,
            pending,
            prefix=self._config.query_prefix,
            normalize=self._config.normalize,
            batch_size=batch_size,
        )
        if embeddings.shape[1] != self._embeddings.shape[1]:
            raise ValueError("Query and document embeddings have different dimensions.")
        for query, embedding in zip(pending, embeddings):
            self._query_cache[query] = embedding.astype(np.float64)

    def _scores(self, query: str) -> np.ndarray:
        # One scoring path (full matrix, float64) so search and score_documents agree exactly.
        return self._embeddings @ self._query_cache[query]

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("Retriever closed.")

    @property
    def num_documents(self) -> int:
        return len(self._doc_ids)

    @property
    def doc_ids(self) -> tuple[str, ...]:
        return tuple(self._doc_ids)

    @property
    def document_embeddings(self) -> np.ndarray:
        return self._embeddings

    @property
    def model(self) -> Encoder:
        return self._model

    @property
    def config(self) -> EncoderConfig:
        return self._config

    @property
    def manifest(self) -> dict[str, Any]:
        return dict(self._manifest)

    @property
    def device(self) -> str:
        return str(getattr(self._model, "device", "unknown"))

    def close(self) -> None:
        self._closed = True
        self._query_cache.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def open_dense_retriever(
    collection_file: Path,
    index_root: Path,
    abstracts: Mapping[str, Abstract],
    model_name: str,
    *,
    device: str | None = None,
    batch_size: int = 32,
    model: Encoder | None = None,
    show_progress: bool = False,
) -> DenseRetriever:
    """Build or refresh the index for `model_name` if needed, then open a retriever on it."""
    config = get_encoder_config(model_name)

    documents = read_collection(collection_file)
    from_abstracts = [
        (doc_id, _render_document(abstracts[doc_id]))
        for doc_id, _ in documents
        if doc_id in abstracts
    ]
    if len(documents) != len(abstracts) or texts_sha256(documents) != texts_sha256(from_abstracts):
        raise ValueError(f"{collection_file} does not match the raw dataset. Re-run prepare.")

    if model is None:
        model = load_encoder(config, device)
    index_dir = Path(index_root) / config.name
    build_dense_index(
        collection_file,
        index_dir,
        config,
        model=model,
        batch_size=batch_size,
        show_progress=show_progress,
    )
    return DenseRetriever(index_dir, abstracts, config=config, model=model)
