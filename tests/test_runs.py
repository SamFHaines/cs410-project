import json

import pytest
from conftest import make_abstract

from scifact_search.models import SearchHit
from scifact_search.runs import write_trec_run


def _hit(doc_id, score):
    return SearchHit(abstract=make_abstract(doc_id, f"T{doc_id}", "s"), score=score)


def test_trec_format_and_order(tmp_path):
    results = {
        "10": [_hit("5", 0.25)],
        "2": [_hit("7", 0.5), _hit("3", 0.875)],
        "9": [],
    }
    path = tmp_path / "out" / "run.trec"
    lines = write_trec_run(results, path, run_tag="dense-test")

    assert lines == 3
    assert path.read_text(encoding="utf-8").splitlines() == [
        "2 Q0 3 1 0.875 dense-test",
        "2 Q0 7 2 0.5 dense-test",
        "10 Q0 5 1 0.25 dense-test",
    ]


def test_ties_written_doc_id_descending(tmp_path):
    results = {"1": [_hit("10", 0.5), _hit("9", 0.5), _hit("11", 0.5)]}
    path = tmp_path / "run.trec"
    write_trec_run(results, path, run_tag="t")
    assert [line.split()[2] for line in path.read_text().splitlines()] == ["9", "11", "10"]


def test_scores_keep_full_precision(tmp_path):
    score = 0.1 + 0.2
    path = tmp_path / "run.trec"
    write_trec_run({"1": [_hit("1", score)]}, path, run_tag="t")
    assert float(path.read_text().split()[4]) == score


def test_metadata_sidecar(tmp_path):
    path = tmp_path / "run.trec"
    write_trec_run({"1": [_hit("1", 1.0)]}, path, run_tag="t", metadata={"model": "m"})
    assert json.loads((tmp_path / "run.trec.json").read_text()) == {"model": "m"}


def test_failed_write_keeps_previous_run(tmp_path):
    path = tmp_path / "run.trec"
    write_trec_run({"1": [_hit("1", 1.0)]}, path, run_tag="t")
    before = path.read_text()

    with pytest.raises(ValueError):
        write_trec_run({"1": [_hit("2", 1.0)], "2": [_hit("3", float("nan"))]}, path, run_tag="t")
    assert path.read_text() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run.trec"]


def test_stale_sidecar_removed(tmp_path):
    path = tmp_path / "run.trec"
    write_trec_run({"1": [_hit("1", 1.0)]}, path, run_tag="t", metadata={"model": "old"})
    write_trec_run({"1": [_hit("1", 1.0)]}, path, run_tag="t")
    assert not (tmp_path / "run.trec.json").exists()


@pytest.mark.parametrize(
    "results, tag",
    [
        ({"1": [_hit("1", 1.0)]}, "bad tag"),
        ({"1": [_hit("1", 1.0)]}, ""),
        ({"1": [_hit("1", 1.0), _hit("1", 0.5)]}, "t"),
        ({"1": [_hit("1", float("nan"))]}, "t"),
    ],
)
def test_invalid_runs_rejected(tmp_path, results, tag):
    with pytest.raises(ValueError):
        write_trec_run(results, tmp_path / "run.trec", run_tag=tag)
