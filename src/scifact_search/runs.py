import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .models import SearchHit

"""
TREC run format, one line per retrieved document:
    <query id> Q0 <doc id> <rank> <score> <run tag>
trec_eval / ir_measures ignore the rank column and re-sort by score descending, then doc id
descending, so hits are written in that same order.
"""


def _query_sort_key(query_id: str) -> tuple[int, int | str]:
    return (0, int(query_id)) if query_id.isdigit() else (1, query_id)


def _check_token(value: str, what: str) -> None:
    if not value or any(c.isspace() for c in value):
        raise ValueError(f"Invalid {what} for a TREC run file: {value!r}")


def write_trec_run(
    results: Mapping[str, Sequence[SearchHit]],
    file: Path,
    *,
    run_tag: str,
    metadata: Mapping[str, Any] | None = None,
) -> int:
    _check_token(run_tag, "run tag")
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    sidecar = file.with_name(file.name + ".json")
    temp_file = file.with_name(file.name + ".tmp")

    try:
        lines_written = _write_lines(results, temp_file, run_tag)
        temp_file.replace(file)
    finally:
        temp_file.unlink(missing_ok=True)

    if metadata is not None:
        sidecar.write_text(json.dumps(dict(metadata), indent=2), encoding="utf-8")
    else:
        sidecar.unlink(missing_ok=True)

    return lines_written


def _write_lines(results: Mapping[str, Sequence[SearchHit]], file: Path, run_tag: str) -> int:
    lines_written = 0
    with file.open("w", encoding="utf-8") as f:
        for query_id in sorted(results, key=_query_sort_key):
            _check_token(query_id, "query id")
            hits = sorted(
                results[query_id], key=lambda h: (h.score, h.abstract.doc_id), reverse=True
            )
            seen = set()
            for rank, hit in enumerate(hits, start=1):
                doc_id = hit.abstract.doc_id
                _check_token(doc_id, "doc id")
                if doc_id in seen:
                    raise ValueError(f"Duplicate doc id {doc_id} for query {query_id}")
                if not math.isfinite(hit.score):
                    raise ValueError(f"Non-finite score for query {query_id}, doc {doc_id}")
                seen.add(doc_id)
                f.write(f"{query_id} Q0 {doc_id} {rank} {float(hit.score)!r} {run_tag}\n")
                lines_written += 1
    return lines_written
