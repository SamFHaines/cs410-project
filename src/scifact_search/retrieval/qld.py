import math
from collections.abc import Mapping
from pathlib import Path

from pyserini.search.lucene import LuceneSearcher

from ..lucene_indexing import INDEX_MANIFEST
from ..models import Abstract, SearchHit
from .base import Retriever


class QLDRetriever(Retriever):
    def __init__(
        self,
        index_dir: Path,
        abstracts: Mapping[str, Abstract],
        *,
        mu: float = 1000.0,
        searcher_factory=None,
    ):

        if not math.isfinite(mu) or mu <= 0:
            raise ValueError("mu should be, mu > 0 and finite.")

        index_dir = Path(index_dir)

        if not (index_dir / INDEX_MANIFEST).is_file() or not any(index_dir.glob("segments_*")):
            raise FileNotFoundError(
                f"Completed Lucene index not found: {index_dir}. Run index-bm25 first."
            )

        if searcher_factory is None:
            searcher_factory = LuceneSearcher

        self._abstracts = abstracts
        self._closed = False
        self._searcher = searcher_factory(str(index_dir))

        try:
            self._searcher.set_qld(mu=mu)
            if self.num_documents != len(abstracts):
                raise ValueError(
                    "Index document count differs from the supplied abstract metadata."
                )
        except Exception:
            self.close()
            raise

    def search(self, query: str, *, top_k: int = 10) -> list[SearchHit]:

        if self._closed:
            raise RuntimeError("Retriever closed.")
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k out of range")
        if not query.strip():
            return []

        results = []
        seen = set()

        for hit in self._searcher.search(query, k=top_k):
            doc_id, score = str(hit.docid), float(hit.score)

            if doc_id not in self._abstracts:
                raise ValueError("Index/metadata mismatch")
            if doc_id in seen:
                raise ValueError("Duplicate")

            seen.add(doc_id)
            results.append(SearchHit(abstract=self._abstracts[doc_id], score=score))

        return results

    @property
    def num_documents(self) -> int:
        return int(self._searcher.num_docs)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._searcher.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
