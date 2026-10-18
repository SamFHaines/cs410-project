import json
from pathlib import Path
from types import MappingProxyType
from typing import Iterable, Mapping

from .dataset import SciFactDataset
from .models import Abstract, PreparedDataset, Query, Split


def _render_document(abstract: Abstract) -> str:
    title_split = abstract.title.split()
    sentences_split = " ".join(s.text for s in abstract.sentences).split()
    return " ".join(title_split + sentences_split)


def _write_collection(abstracts: Iterable[Abstract], file: Path) -> int:
    lines_written = 0
    with open(file, "w", encoding="utf-8") as f:
        for abstract in sorted(abstracts, key=lambda a: int(a.doc_id)):
            f.write(json.dumps({
                "id": abstract.doc_id,
                "contents": _render_document(abstract)
            }))
            f.write("\n")
            lines_written += 1
    return lines_written


def _write_queries(queries: Iterable[Query], jsonl_file: Path, tsv_file: Path) -> int:
    lines_written = 0
    with (
        open(jsonl_file, "w", encoding="utf-8") as f_jsonl,
        open(tsv_file, "w", encoding="utf-8") as f_tsv,
    ):
        for query in sorted(queries, key=lambda q: int(q.query_id)):
            f_jsonl.write(json.dumps({
                "id": query.query_id,
                "text": query.text
            }) + "\n")
            tsv_text = (
                query.text.replace("\t", " ").replace("\n", " ").replace("\r", " ")
            )
            f_tsv.write(query.query_id + "\t" + tsv_text + "\n")
            lines_written += 1
    return lines_written


def _write_qrels(qrels: Mapping[str, Mapping[str, int]], file: Path) -> int:
    lines_written = 0
    with open(file, "w", encoding="utf-8") as f:
        for query_id in sorted(qrels, key=lambda query_id: int(query_id)):
            for doc_id in sorted(qrels[query_id], key=lambda doc_id: int(doc_id)):
                f.write("\t".join((query_id, "0", doc_id, str(qrels[query_id][doc_id]))) + "\n")
                lines_written += 1
    return lines_written


def export(dataset: SciFactDataset, output_dir: Path) -> PreparedDataset:
    output_dir.mkdir(parents=True, exist_ok=True)

    collection_dir = output_dir / "collection"
    collection_dir.mkdir(exist_ok=True)
    collection_file = collection_dir / "corpus.jsonl"
    _write_collection(dataset.abstracts.values(), collection_file)

    queries_dir = output_dir / "queries"
    queries_dir.mkdir(exist_ok=True)
    query_files: dict[Split, Path] = {}
    topic_files: dict[Split, Path] = {}
    for split in dataset.claims:
        query_files[split] = queries_dir / f"{split}.jsonl"
        topic_files[split] = queries_dir / f"{split}.tsv"
        _write_queries(dataset.iter_queries(split), query_files[split], topic_files[split])

    qrels_dir = output_dir / "qrels"
    qrels_dir.mkdir(exist_ok=True)
    qrels_files: dict[Split, Path] = {}
    for split in dataset.claims:
        if split == "test":
            continue
        qrels_files[split] = qrels_dir / f"{split}.tsv"
        _write_qrels(dataset.qrels(split), qrels_files[split])

    evaluation_query_ids: dict[Split, tuple[str, ...]] = {
        s: dataset.evaluation_query_ids(s) for s in dataset.claims if s != "test"
    }

    return PreparedDataset(
        root=output_dir,
        collection_file=collection_file,
        query_files=MappingProxyType(query_files),
        topic_files=MappingProxyType(topic_files),
        qrels_files=MappingProxyType(qrels_files),
        evaluation_query_ids=MappingProxyType(evaluation_query_ids),
    )
