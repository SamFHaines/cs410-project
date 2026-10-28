from collections.abc import Mapping
from math import isfinite
from typing import Literal, TypedDict

from ..models import Abstract, SearchHit
from .base import Retriever


class _CombinedResult(TypedDict):
    lexical_rank: int | None
    lexical_score: float | None
    dense_rank: int | None
    dense_score: float | None


class HybridRetriever(Retriever):
    def __init__(
        self,
        lexical: Retriever,
        dense: Retriever,
        *,
        method: Literal["rrf", "cc"] = "rrf",
        candidate_k: int = 100,
        rrf_k: float = 60.0,
        cc_alpha: float = 0.5,
    ):
        self.lexical = lexical
        self.dense = dense
        if method not in ("rrf", "cc"):
            raise ValueError(f"Invalid method '{method}', expected 'cc' or 'rrf'")
        self.method = method
        if type(candidate_k) is not int or candidate_k < 1:
            raise ValueError("candidate_k must be a positive integer")
        self.candidate_k = candidate_k
        if (
            isinstance(rrf_k, bool)
            or not isinstance(rrf_k, (int, float))
            or not isfinite(rrf_k)
            or rrf_k <= 0
        ):
            raise ValueError("rrf_k must be a positive, finite number")
        self.rrf_k = rrf_k
        if (
            isinstance(cc_alpha, bool)
            or not isinstance(cc_alpha, (int, float))
            or not isfinite(cc_alpha)
            or cc_alpha < 0
            or cc_alpha > 1
        ):
            raise ValueError(
                "cc_alpha must be a finite number between 0 and 1 (inclusive)"
            )
        self.cc_alpha = cc_alpha

    def _search_rrf(
        self, combined_results: Mapping[Abstract, _CombinedResult], top_k: int
    ) -> list[SearchHit]:
        to_return: list[SearchHit] = []
        for abstract in combined_results:
            lexical_rank = combined_results[abstract]["lexical_rank"]
            dense_rank = combined_results[abstract]["dense_rank"]
            if not lexical_rank and not dense_rank:
                continue
            to_return.append(
                SearchHit(
                    abstract,
                    (
                        (1 / (self.rrf_k + lexical_rank) if lexical_rank else 0.0)
                        + (1 / (self.rrf_k + dense_rank) if dense_rank else 0.0)
                    ),
                )
            )
        return sorted(
            to_return, key=lambda h: (h.score, h.abstract.doc_id), reverse=True
        )[:top_k]

    def _search_cc(
        self, combined_results: Mapping[Abstract, _CombinedResult], top_k: int
    ) -> list[SearchHit]:
        to_return: list[SearchHit] = []
        all_lexical_scores = tuple(
            float(s)
            for s in (combined_results[a]["lexical_score"] for a in combined_results)
            if s is not None
        )
        if not all_lexical_scores:
            all_lexical_scores = (0.0,)
        min_lexical_score, max_lexical_score = (
            min(all_lexical_scores),
            max(all_lexical_scores),
        )
        all_dense_scores = tuple(
            float(s)
            for s in (combined_results[a]["dense_score"] for a in combined_results)
            if s is not None
        )
        if not all_dense_scores:
            all_dense_scores = (0.0,)
        min_dense_score, max_dense_score = min(all_dense_scores), max(all_dense_scores)
        for abstract in combined_results:
            lexical_score = combined_results[abstract]["lexical_score"]
            dense_score = combined_results[abstract]["dense_score"]
            lexical_score_std = (
                (lexical_score - min_lexical_score)
                / (max_lexical_score - min_lexical_score)
                if lexical_score is not None and max_lexical_score > min_lexical_score
                else 0.0
            )
            dense_score_std = (
                (dense_score - min_dense_score) / (max_dense_score - min_dense_score)
                if dense_score is not None and max_dense_score > min_dense_score
                else 0.0
            )
            to_return.append(
                SearchHit(
                    abstract,
                    (1 - self.cc_alpha) * lexical_score_std
                    + self.cc_alpha * dense_score_std,
                )
            )
        return sorted(
            to_return, key=lambda h: (h.score, h.abstract.doc_id), reverse=True
        )[:top_k]

    def search(self, query: str, *, top_k: int = 10) -> list[SearchHit]:
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if not query.strip():
            return []

        k_to_retrieve = max(top_k, self.candidate_k)
        lexical_results = self.lexical.search(query, top_k=k_to_retrieve)
        dense_results = self.dense.search(query, top_k=k_to_retrieve)

        combined_results: dict[Abstract, _CombinedResult] = {
            a: {
                "lexical_rank": None,
                "lexical_score": None,
                "dense_rank": None,
                "dense_score": None,
            }
            for a in set(h.abstract for h in lexical_results).union(
                h.abstract for h in dense_results
            )
        }
        for i, hit in enumerate(lexical_results, start=1):
            combined_results[hit.abstract].update(
                {"lexical_rank": i, "lexical_score": hit.score}
            )
        for i, hit in enumerate(dense_results, start=1):
            combined_results[hit.abstract].update(
                {"dense_rank": i, "dense_score": hit.score}
            )

        match self.method:
            case "rrf":
                return self._search_rrf(combined_results, top_k)
            case "cc":
                return self._search_cc(combined_results, top_k)
            case _:
                raise ValueError(
                    f"Invalid method '{self.method}', expected 'cc' or 'rrf'"
                )
