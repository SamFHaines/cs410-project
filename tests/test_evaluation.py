import csv
import json
import math

import pytest

from scifact_search import cli
from scifact_search.dataset import SciFactDataset
from scifact_search.evaluation import (
    METRIC_NAMES,
    evaluate_run,
    evaluation_qrels,
    write_evaluations,
)
from scifact_search.models import SearchHit


def _write_jsonl(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def _write_run(path, ranking, split="dev"):
    lines = [
        f"{qid} Q0 {doc} {rank} {100 - rank} test"
        for qid, docs in ranking.items()
        for rank, doc in enumerate(docs, start=1)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.with_name(path.name + ".json").write_text(json.dumps({"split": split}), encoding="utf-8")
    return path


@pytest.fixture
def raw_dir(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    _write_jsonl(
        raw / "corpus.jsonl",
        [
            {"doc_id": i, "title": f"Doc {i}", "abstract": [f"Text {i}."], "structured": False}
            for i in (1, 2, 3)
        ],
    )
    support = [{"sentences": [0], "label": "SUPPORT"}]
    _write_jsonl(
        raw / "claims_train.jsonl",
        [
            {"id": 1, "claim": "Train claim.", "cited_doc_ids": [1], "evidence": {"1": support}},
        ],
    )
    _write_jsonl(
        raw / "claims_dev.jsonl",
        [
            {"id": 3, "claim": "Claim three.", "cited_doc_ids": [2], "evidence": {"2": support}},
            {
                "id": 5,
                "claim": "Claim five.",
                "cited_doc_ids": [1, 3],
                "evidence": {"1": support, "3": support},
            },
            {"id": 12, "claim": "Unjudged claim.", "cited_doc_ids": [], "evidence": {}},
        ],
    )
    _write_jsonl(raw / "claims_test.jsonl", [{"id": 20, "claim": "Test claim."}])
    return raw


@pytest.fixture
def qrels(raw_dir):
    return evaluation_qrels(SciFactDataset(raw_dir), "dev")


def test_evaluation_qrels_drop_unjudged_claims(qrels):
    assert qrels == {"3": {"2": 1}, "5": {"1": 1, "3": 1}}


def test_evaluate_run(tmp_path, qrels):
    run = _write_run(
        tmp_path / "dense-dev.trec", {"3": ["2", "1", "3"], "5": ["2", "1"], "12": ["3"]}
    )
    result = evaluate_run(run, qrels, "dev")

    assert result.run_name == "dense-dev"
    assert result.depth == 2
    assert result.per_claim["3"] == {
        "nDCG@10": 1.0,
        "AP@10": 1.0,
        "R@10": 1.0,
        "P@10": 0.1,
        "R@100": 1.0,
    }
    five = result.per_claim["5"]
    assert five["R@10"] == 0.5 and five["P@10"] == 0.1 and five["AP@10"] == 0.25
    assert five["nDCG@10"] == pytest.approx((1 / math.log2(3)) / (1 + 1 / math.log2(3)))
    assert result.summary["R@10"] == 0.75


def test_claims_missing_from_run_score_zero(tmp_path, qrels):
    run = _write_run(tmp_path / "partial.trec", {"3": ["2"]})
    result = evaluate_run(run, qrels, "dev")

    assert result.per_claim["5"] == dict.fromkeys(METRIC_NAMES, 0.0)
    assert result.depth == 0
    assert result.summary["nDCG@10"] == 0.5


def test_evaluate_run_rejects_wrong_split(tmp_path, qrels):
    run = _write_run(tmp_path / "train.trec", {"3": ["2"]}, split="train")
    with pytest.raises(ValueError, match="split 'train'"):
        evaluate_run(run, qrels, "dev")


def test_evaluate_run_rejects_run_without_judged_claims(tmp_path, qrels):
    run = _write_run(tmp_path / "other.trec", {"12": ["1"]})
    with pytest.raises(ValueError, match="no results"):
        evaluate_run(run, qrels, "dev")


def test_write_evaluations(tmp_path, qrels):
    a = evaluate_run(_write_run(tmp_path / "a.trec", {"3": ["2"], "5": ["1", "3"]}), qrels, "dev")
    b = evaluate_run(_write_run(tmp_path / "b.trec", {"3": ["1"], "5": ["3"]}), qrels, "dev")
    summary_file, per_claim_file = write_evaluations([a, b], "dev", tmp_path / "out")

    with summary_file.open(encoding="utf-8", newline="") as f:
        summary = list(csv.DictReader(f))
    assert [r["run"] for r in summary] == ["a", "b"]
    assert list(summary[0]) == ["run", "num_claims", "depth", *METRIC_NAMES]
    assert summary[0]["nDCG@10"] == "1.0" and summary[0]["num_claims"] == "2"

    with per_claim_file.open(encoding="utf-8", newline="") as f:
        per_claim = list(csv.DictReader(f))
    assert [(r["claim_id"], r["run"]) for r in per_claim] == [
        ("3", "a"),
        ("5", "a"),
        ("3", "b"),
        ("5", "b"),
    ]
    assert per_claim[2]["R@10"] == "0.0" and per_claim[3]["R@10"] == "0.5"


def test_evaluate_cli(tmp_path, raw_dir, capsys):
    run = _write_run(tmp_path / "dense-dev.trec", {"3": ["2"], "5": ["1", "3"]})
    assert (
        cli.main(
            [
                "evaluate",
                "--split",
                "dev",
                "--runs",
                str(run),
                "--raw-dir",
                str(raw_dir),
                "--output-dir",
                str(tmp_path / "out"),
            ]
        )
        == 0
    )

    out = capsys.readouterr().out
    assert "dense-dev" in out and "2 judged dev claims" in out
    assert "R@100 is understated" in out
    assert (tmp_path / "out" / "metrics_dev.csv").is_file()
    assert (tmp_path / "out" / "per_claim_dev.csv").is_file()


def test_run_bm25_cli(tmp_path, raw_dir, monkeypatch):
    from scifact_search.retrieval import bm25

    class FakeBM25:
        def __init__(self, index_dir, abstracts, *, k1, b):
            self.params = (k1, b)
            self.abstracts = abstracts

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def search(self, query, *, top_k):
            return [
                SearchHit(self.abstracts[doc_id], 3.0 - i)
                for i, doc_id in enumerate(["2", "1", "3"][:top_k])
            ]

    monkeypatch.setattr(bm25, "BM25Retriever", FakeBM25)
    output = tmp_path / "bm25-dev.trec"
    assert (
        cli.main(
            [
                "run-bm25",
                "--split",
                "dev",
                "--top-k",
                "2",
                "--k1",
                "1.5",
                "--b",
                "0.5",
                "--raw-dir",
                str(raw_dir),
                "--output",
                str(output),
            ]
        )
        == 0
    )

    lines = output.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 6 and lines[0].split()[:4] == ["3", "Q0", "2", "1"]
    metadata = json.loads(output.with_name(output.name + ".json").read_text(encoding="utf-8"))
    assert metadata["split"] == "dev" and metadata["k1"] == 1.5 and metadata["b"] == 0.5
