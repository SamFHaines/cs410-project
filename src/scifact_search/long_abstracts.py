import csv
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .dataset import SciFactDataset
from .dense_indexing import build_embeddings_index, fingerprint, load_dense_index, texts_sha256
from .export import _render_document
from .models import Abstract, SearchHit
from .retrieval.base import Retriever
from .retrieval.dense import (
    DenseRetriever,
    _check_top_k,
    open_dense_retriever,
    rank_rows,
    tie_ranks,
)
from .retrieval.encoders import Encoder, EncoderConfig

SplitMode = Literal["long", "long-head", "all"]
SPLIT_MODES: tuple[SplitMode, ...] = ("long", "long-head", "all")


def _join(title: str, sentences: Sequence[str]) -> str:
    return " ".join(" ".join([title, *sentences]).split())


def split_into_passages(
    abstract: Abstract, window: int, num_sentences: int | None = None
) -> list[str]:
    if window < 1:
        raise ValueError("window must be at least 1")
    sentences = [s.text for s in abstract.sentences][:num_sentences]
    if not sentences:
        return [_join(abstract.title, [])]
    return [
        _join(abstract.title, sentences[i : i + window]) for i in range(0, len(sentences), window)
    ]


def _token_count(model: Encoder, text: str) -> int:
    return len(
        model.tokenizer(text, add_special_tokens=True, truncation=False, verbose=False)["input_ids"]
    )


def truncation_points(
    model: Encoder, config: EncoderConfig, abstracts: Mapping[str, Abstract]
) -> dict[str, int]:
    limit = config.max_seq_length
    prefix = config.document_prefix
    points = {}
    for doc_id, abstract in abstracts.items():
        if _token_count(model, prefix + _render_document(abstract)) <= limit:
            continue
        sentences = [s.text for s in abstract.sentences]
        low, high = 0, len(sentences)
        while low < high:
            mid = (low + high) // 2
            if _token_count(model, prefix + _join(abstract.title, sentences[: mid + 1])) > limit:
                high = mid
            else:
                low = mid + 1
        points[doc_id] = min(low, max(len(sentences) - 1, 0))
    return points


def passage_documents(
    abstracts: Mapping[str, Abstract],
    doc_ids: Sequence[str],
    window: int,
    head_sentences: Mapping[str, int] | None = None,
) -> list[tuple[str, str]]:
    documents = []
    for doc_id in doc_ids:
        limit = None if head_sentences is None else head_sentences[doc_id]
        for k, text in enumerate(split_into_passages(abstracts[doc_id], window, limit)):
            documents.append((f"{doc_id}#{k}", text))
    return documents


class PassageRetriever(Retriever):
    def __init__(
        self,
        whole: DenseRetriever,
        passage_index_dir: Path,
        passages: Sequence[tuple[str, str]],
        split_doc_ids: set[str],
        abstracts: Mapping[str, Abstract],
    ):
        embeddings, passage_ids, manifest = load_dense_index(passage_index_dir)
        expected_ids = [passage_id for passage_id, _ in passages]
        if passage_ids != expected_ids or manifest.get("texts_sha256") != texts_sha256(passages):
            raise ValueError(f"Passage index {passage_index_dir} does not match the passages.")
        expected = fingerprint(whole.config, manifest["texts_sha256"])
        if any(manifest.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Passage index {passage_index_dir} was built with other settings.")

        passage_rows = defaultdict(list)
        for row, passage_id in enumerate(passage_ids):
            passage_rows[passage_id.rsplit("#", 1)[0]].append(row)
        if not split_doc_ids <= passage_rows.keys():
            raise ValueError("Some split documents have no passages.")

        doc_ids = whole.doc_ids
        blocks, starts, num_units = [], [], 0
        passage_matrix = embeddings.astype(np.float64)
        for row, doc_id in enumerate(doc_ids):
            starts.append(num_units)
            if doc_id in split_doc_ids:
                blocks.append(passage_matrix[passage_rows[doc_id]])
            else:
                blocks.append(whole.document_embeddings[row : row + 1])
            num_units += len(blocks[-1])

        self._whole = whole
        self._abstracts = abstracts
        self._doc_ids = doc_ids
        self._units = np.vstack(blocks)
        self._starts = np.array(starts, dtype=np.int64)
        self._tie_rank = tie_ranks(doc_ids)
        self._passage_manifest = manifest
        self._num_split = len(split_doc_ids)

    def search(self, query: str, *, top_k: int = 10) -> list[SearchHit]:
        return self.batch_search([query], top_k=top_k)[0]

    def batch_search(
        self, queries: Sequence[str], *, top_k: int = 10, batch_size: int = 32
    ) -> list[list[SearchHit]]:
        _check_top_k(top_k)
        if isinstance(queries, str):
            raise ValueError("batch_search expects a sequence of queries, not a single string.")
        queries = list(queries)
        self._whole.encode_queries(queries, batch_size)
        k = min(top_k, len(self._doc_ids))
        results = []
        for query in queries:
            if not query.strip():
                results.append([])
                continue
            scores = self.document_scores(query)
            results.append(
                [
                    SearchHit(
                        abstract=self._abstracts[self._doc_ids[row]], score=float(scores[row])
                    )
                    for row in rank_rows(scores, self._tie_rank, k)
                ]
            )
        return results

    def document_scores(self, query: str) -> np.ndarray:
        unit_scores = self._units @ self._whole.query_embedding(query)
        return np.maximum.reduceat(unit_scores, self._starts)

    @property
    def num_units(self) -> int:
        return len(self._units)

    @property
    def num_split_documents(self) -> int:
        return self._num_split

    @property
    def passage_manifest(self) -> dict[str, Any]:
        return dict(self._passage_manifest)

    @property
    def whole(self) -> DenseRetriever:
        return self._whole

    def close(self) -> None:
        self._whole.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


SUBSETS = (
    "all",
    "no_long_relevant",
    "any_long_relevant",
    "some_evidence_past_cut",
    "all_evidence_past_cut",
    "all_evidence_after_cut_sentence",
    "all_evidence_before_cut",
)
INDEX_KEYS = ("model_id", "max_seq_length", "document_prefix", "texts_sha256")


def sign_test(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n
    return min(1.0, 2 * tail)


def read_ranking(run_file: Path) -> dict[str, list[str]]:
    ranked: dict[str, list[tuple[int, str]]] = defaultdict(list)
    with Path(run_file).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                query_id, _, doc_id, rank, *_ = line.split()
                ranked[query_id].append((int(rank), doc_id))
    return {query_id: [doc for _, doc in sorted(docs)] for query_id, docs in ranked.items()}


def _shared_truncation_points(run_files: Sequence[Path], split: str) -> dict[str, int]:
    reference = None
    points = None
    for run_file in map(Path, run_files):
        sidecar_file = run_file.with_name(run_file.name + ".json")
        if not sidecar_file.is_file():
            raise FileNotFoundError(f"Run metadata not found: {sidecar_file}")
        sidecar = json.loads(sidecar_file.read_text(encoding="utf-8"))
        if sidecar.get("split") != split:
            raise ValueError(
                f"{run_file} was made for split {sidecar.get('split')!r}, not {split!r}."
            )
        index = {key: sidecar.get("index", {}).get(key) for key in INDEX_KEYS}
        if reference is None:
            reference = index
        elif index != reference:
            raise ValueError(f"{run_file} uses a different model or document text from the others.")
        if "truncation_points" in sidecar:
            if points is None:
                points = sidecar["truncation_points"]
            elif sidecar["truncation_points"] != points:
                raise ValueError(f"{run_file} has different truncation points from the others.")
    if points is None:
        raise ValueError("At least one run must come from run-dense-split.")
    return points


def claim_subsets(
    claims: Mapping[str, Any], qrels: Mapping[str, Any], points: Mapping[str, int]
) -> dict[str, set[str]]:
    subsets = {name: set() for name in SUBSETS}
    for claim_id in qrels:
        subsets["all"].add(claim_id)
        evidence = claims[claim_id].evidence or {}
        long_relevant = [a for a in evidence if a.doc_id in points]
        if not long_relevant:
            subsets["no_long_relevant"].add(claim_id)
            continue
        subsets["any_long_relevant"].add(claim_id)
        for abstract in long_relevant:
            cut = points[abstract.doc_id]
            indices = [i for e in evidence[abstract] for i in e.sentence_indices]
            if not indices:
                continue
            if any(i >= cut for i in indices):
                subsets["some_evidence_past_cut"].add(claim_id)
            if all(i >= cut for i in indices):
                subsets["all_evidence_past_cut"].add(claim_id)
            if all(i > cut for i in indices):
                subsets["all_evidence_after_cut_sentence"].add(claim_id)
            if all(i < cut for i in indices):
                subsets["all_evidence_before_cut"].add(claim_id)
    return subsets


def compare_runs(
    baseline: Path, runs: Sequence[Path], dataset: SciFactDataset, split: str
) -> list[dict[str, Any]]:
    from .evaluation import evaluate_run, evaluation_qrels

    points = _shared_truncation_points([baseline, *runs], split)
    qrels = evaluation_qrels(dataset, split)
    subsets = claim_subsets(dataset.claims[split], qrels, points)

    def long_nonrelevant_top10(run_file: Path) -> dict[str, int]:
        ranking = read_ranking(run_file)
        return {
            q: sum(1 for d in ranking.get(q, [])[:10] if d in points and d not in qrels[q])
            for q in qrels
        }

    base_scores = evaluate_run(baseline, qrels, split).per_claim
    base_long = long_nonrelevant_top10(baseline)
    rows = []
    for run in runs:
        scores = evaluate_run(run, qrels, split).per_claim
        run_long = long_nonrelevant_top10(run)
        for name in SUBSETS:
            ids = sorted(subsets[name], key=int)
            diffs = [scores[q]["nDCG@10"] - base_scores[q]["nDCG@10"] for q in ids]
            wins = sum(d > 0 for d in diffs)
            losses = sum(d < 0 for d in diffs)
            rows.append(
                {
                    "baseline": Path(baseline).name.removesuffix(".trec"),
                    "run": Path(run).name.removesuffix(".trec"),
                    "subset": name,
                    "num_claims": len(ids),
                    "baseline_ndcg10": _mean(base_scores[q]["nDCG@10"] for q in ids),
                    "run_ndcg10": _mean(scores[q]["nDCG@10"] for q in ids),
                    "diff": _mean(diffs),
                    "wins": wins,
                    "ties": len(ids) - wins - losses,
                    "losses": losses,
                    "sign_test_p": sign_test(wins, losses),
                    "baseline_long_nonrelevant_top10": _mean(base_long[q] for q in ids),
                    "run_long_nonrelevant_top10": _mean(run_long[q] for q in ids),
                }
            )
    return rows


def _mean(values) -> float:
    values = list(values)
    return round(sum(values) / len(values), 4) if values else float("nan")


def write_comparison(rows: Sequence[Mapping[str, Any]], file: Path) -> None:
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def open_passage_retriever(
    collection_file: Path,
    index_root: Path,
    passage_root: Path,
    abstracts: Mapping[str, Abstract],
    model_name: str,
    *,
    mode: SplitMode,
    window: int,
    device: str | None = None,
    batch_size: int = 32,
    model: Encoder | None = None,
    show_progress: bool = False,
) -> tuple[PassageRetriever, dict[str, int]]:
    if mode not in SPLIT_MODES:
        raise ValueError(f"Unknown mode {mode!r}. Valid options: {', '.join(SPLIT_MODES)}")
    whole = open_dense_retriever(
        collection_file,
        index_root,
        abstracts,
        model_name,
        device=device,
        batch_size=batch_size,
        model=model,
        show_progress=show_progress,
    )
    try:
        config = whole.config
        points = truncation_points(whole.model, config, abstracts)
        doc_ids = whole.doc_ids
        if mode == "all":
            split_ids = set(doc_ids)
            passages = passage_documents(abstracts, doc_ids, window)
            scope = "full"
        elif mode == "long":
            split_ids = set(points)
            passages = passage_documents(abstracts, doc_ids, window)
            scope = "full"
        else:
            split_ids = set(points)
            long_ids = [doc_id for doc_id in doc_ids if doc_id in points]
            heads = {doc_id: max(points[doc_id], 1) for doc_id in long_ids}
            passages = passage_documents(abstracts, long_ids, window, heads)
            scope = "head"

        passage_dir = Path(passage_root) / config.name / f"w{window}-{scope}"
        build_embeddings_index(
            passages,
            passage_dir,
            config,
            model=whole.model,
            batch_size=batch_size,
            show_progress=show_progress,
        )
        retriever = PassageRetriever(whole, passage_dir, passages, split_ids, abstracts)
    except BaseException:
        whole.close()
        raise
    return retriever, points
