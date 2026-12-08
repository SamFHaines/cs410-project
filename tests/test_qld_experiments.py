import csv
import json
import math
import sys
from types import ModuleType, SimpleNamespace

import pytest

from scifact_search import cli, qld_experiments
from scifact_search.models import SearchHit


def _write_jsonl(path, records):
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


def _read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def _metadata(run_file):
    return json.loads(run_file.with_name(run_file.name + ".json").read_text(encoding="utf-8"))


@pytest.fixture
def raw_dir(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    _write_jsonl(
        raw / "corpus.jsonl",
        [
            {
                "doc_id": doc_id,
                "title": f"Document {doc_id}",
                "abstract": [f"Text {doc_id}."],
                "structured": False,
            }
            for doc_id in range(1, 11)
        ],
    )
    support = [{"sentences": [0], "label": "SUPPORT"}]
    _write_jsonl(
        raw / "claims_train.jsonl",
        [
            {
                "id": 1,
                "claim": "Train claim with three relevant documents.",
                "cited_doc_ids": [1, 2, 3],
                "evidence": {str(i): support for i in (1, 2, 3)},
            },
            {
                "id": 2,
                "claim": "Train claim with one relevant document.",
                "cited_doc_ids": [4],
                "evidence": {"4": support},
            },
            # A citation without evidence is still unjudged.
            {"id": 3, "claim": "Unjudged train claim.", "cited_doc_ids": [5], "evidence": {}},
        ],
    )
    _write_jsonl(
        raw / "claims_dev.jsonl",
        [
            {
                "id": 10,
                "claim": "Judged dev claim.",
                "cited_doc_ids": [5],
                "evidence": {"5": support},
            },
            {"id": 11, "claim": "Unjudged dev claim.", "cited_doc_ids": [], "evidence": {}},
        ],
    )
    _write_jsonl(
        raw / "claims_test.jsonl",
        [
            {"id": 20, "claim": "Test claim without annotations."},
        ],
    )
    return raw


@pytest.fixture
def fake_qld(monkeypatch):
    """Exercise the real dataset, run writer and evaluator without importing Pyserini."""
    state = SimpleNamespace(instances=[], calls=[], ranking=None)

    class FakeQLD:
        def __init__(self, index_dir, abstracts, *, mu):
            self.index_dir = index_dir
            self.abstracts = abstracts
            self.mu = mu
            self.closed = False
            state.instances.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.closed = True

        def search(self, query, *, top_k):
            state.calls.append((self.mu, query, top_k))
            ranking = state.ranking(self.mu, query) if state.ranking else list(self.abstracts)
            return [
                SearchHit(self.abstracts[doc_id], 100.0 - rank)
                for rank, doc_id in enumerate(ranking[:top_k])
            ]

    module = ModuleType("scifact_search.retrieval.qld")
    module.QLDRetriever = FakeQLD
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(qld_experiments, "version", lambda package: "test-version")
    return state


@pytest.mark.parametrize(
    ("split", "query_ids", "query_texts"),
    [
        (
            "train",
            {"1", "2", "3"},
            {
                "Train claim with three relevant documents.",
                "Train claim with one relevant document.",
                "Unjudged train claim.",
            },
        ),
        ("dev", {"10", "11"}, {"Judged dev claim.", "Unjudged dev claim."}),
        ("test", {"20"}, {"Test claim without annotations."}),
    ],
)
def test_run_qld_cli_uses_requested_split_mu_and_depth(
    tmp_path, raw_dir, fake_qld, split, query_ids, query_texts
):
    output = tmp_path / "runs" / f"{split}.trec"
    index_dir = tmp_path / "custom-index"
    assert (
        cli.main(
            [
                "run-qld",
                "--split",
                split,
                "--mu",
                "37.5",
                "--top-k",
                "2",
                "--raw-dir",
                str(raw_dir),
                "--index-dir",
                str(index_dir),
                "--output",
                str(output),
            ]
        )
        == 0
    )

    assert set(fake_qld.calls) == {(37.5, query, 2) for query in query_texts}
    assert len(fake_qld.calls) == len(query_ids)
    assert len(fake_qld.instances) == 1
    assert fake_qld.instances[0].index_dir == index_dir
    assert fake_qld.instances[0].closed

    rows = [line.split() for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2 * len(query_ids)
    assert {row[0] for row in rows} == query_ids
    assert all(row[5] == "qld" for row in rows)
    metadata = _metadata(output)
    assert metadata["split"] == split
    assert metadata["mu"] == 37.5
    assert metadata["top_k"] == 2
    assert metadata["num_queries"] == len(query_ids)
    assert metadata["judged_only"] is False


def test_tune_qld_cli_searches_only_judged_train_and_breaks_exact_ties(tmp_path, raw_dir, fake_qld):
    output = tmp_path / "tuning"
    index_dir = tmp_path / "custom-index"
    assert (
        cli.main(
            [
                "tune-qld",
                "--raw-dir",
                str(raw_dir),
                "--index-dir",
                str(index_dir),
                "--output-dir",
                str(output),
                "--mu-values",
                "250",
                "10",
            ]
        )
        == 0
    )

    expected_queries = {
        "Train claim with three relevant documents.",
        "Train claim with one relevant document.",
    }
    assert set(fake_qld.calls) == {
        (mu, query, 100) for mu in (10, 250) for query in expected_queries
    }
    assert len(fake_qld.calls) == 4
    assert {retriever.mu for retriever in fake_qld.instances} == {10, 250}
    assert all(
        retriever.index_dir == index_dir and retriever.closed for retriever in fake_qld.instances
    )

    runs = list((output / "runs").glob("*.trec"))
    assert len(runs) == 2
    for run_file in runs:
        rows = [line.split() for line in run_file.read_text(encoding="utf-8").splitlines()]
        assert {row[0] for row in rows} == {"1", "2"}
        metadata = _metadata(run_file)
        assert metadata["split"] == "train"
        assert metadata["judged_only"] is True
        assert metadata["num_queries"] == 2
        assert metadata["top_k"] == 100
        assert metadata["mu"] in (10, 250)

    scores = _read_csv(output / "mu_scores.csv")
    assert len(scores) == 2
    assert {float(row["mu"]) for row in scores} == {10, 250}
    assert len({row["nDCG@10"] for row in scores}) == 1
    assert all(row["num_claims"] == "2" for row in scores)
    assert {row["claim_id"] for row in _read_csv(output / "per_claim_train.csv")} == {"1", "2"}
    selection = json.loads((output / "selection.json").read_text(encoding="utf-8"))
    assert selection["best_mu"] == 10
    assert selection["metric"] == "nDCG@10"
    assert selection["split"] == "train"
    assert selection["num_claims"] == 2


def _ranking_at_ranks(relevant_docs, relevant_ranks):
    slots = dict(zip(relevant_ranks, relevant_docs))
    others = iter(str(doc_id) for doc_id in range(1, 11) if str(doc_id) not in relevant_docs)
    return [slots[rank] if rank in slots else next(others) for rank in range(1, 11)]


def test_tuning_selects_unrounded_ndcg_even_when_report_rounds_to_a_tie(
    tmp_path, raw_dir, fake_qld
):
    def ranking(mu, query):
        if query == "Train claim with three relevant documents.":
            return _ranking_at_ranks(["1", "2", "3"], [5, 6, 10] if mu == 10 else [7, 8, 10])
        if query == "Train claim with one relevant document.":
            return _ranking_at_ranks(["4"], [10] if mu == 10 else [7])
        pytest.fail(f"Tuning searched an ineligible query: {query}")

    fake_qld.ranking = ranking
    output = tmp_path / "precision"
    selection = qld_experiments.tune_qld(
        raw_dir,
        tmp_path / "index",
        output,
        mu_values=[10, 250],
    )

    scores = {float(row["mu"]): row for row in _read_csv(output / "mu_scores.csv")}
    assert float(scores[10]["nDCG@10"]) == pytest.approx(0.38670952362694533)
    assert float(scores[250]["nDCG@10"]) == pytest.approx(0.3867262521281496)
    assert float(scores[250]["nDCG@10"]) > float(scores[10]["nDCG@10"])
    # AP favors the other candidate, so selecting a different metric also fails this test.
    assert float(scores[250]["AP@10"]) < float(scores[10]["AP@10"])
    rounded = _read_csv(output / "metrics_train.csv")
    assert {row["nDCG@10"] for row in rounded} == {"0.3867"}
    assert selection["best_mu"] == 250
    saved = json.loads((output / "selection.json").read_text(encoding="utf-8"))
    assert saved["best_mu"] == 250
    assert saved["best_metrics"]["nDCG@10"] == float(scores[250]["nDCG@10"])


def test_tuning_existing_output_is_rejected_without_changing_files(
    tmp_path, raw_dir, fake_qld, capsys
):
    output = tmp_path / "existing"
    (output / "runs").mkdir(parents=True)
    (output / "selection.json").write_bytes(b"original selection\n")
    (output / "runs" / "qld-mu-10-train.trec").write_bytes(b"original run\n")

    def contents():
        return {
            path.relative_to(output): path.read_bytes()
            for path in output.rglob("*")
            if path.is_file()
        }

    before = contents()
    assert (
        cli.main(
            [
                "tune-qld",
                "--raw-dir",
                str(raw_dir),
                "--output-dir",
                str(output),
                "--mu-values",
                "10",
            ]
        )
        == 1
    )
    assert "Error:" in capsys.readouterr().err
    assert contents() == before
    assert fake_qld.instances == []


@pytest.mark.parametrize(
    "mu_values",
    [
        [],
        [0],
        [-1],
        [math.nan],
        [math.inf],
        [-math.inf],
        [10, 0],
        [10, math.nan],
    ],
)
def test_tuning_rejects_invalid_mu_before_creating_output(tmp_path, raw_dir, fake_qld, mu_values):
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match="finite.*positive|positive.*finite"):
        qld_experiments.tune_qld(raw_dir, tmp_path / "index", output, mu_values=mu_values)
    assert not output.exists()
    assert fake_qld.instances == []


def test_tune_qld_cli_reports_invalid_mu(tmp_path, raw_dir, fake_qld, capsys):
    output = tmp_path / "invalid-cli"
    assert (
        cli.main(
            [
                "tune-qld",
                "--raw-dir",
                str(raw_dir),
                "--output-dir",
                str(output),
                "--mu-values",
                "10",
                "0",
            ]
        )
        == 1
    )
    assert "mu" in capsys.readouterr().err
    assert not output.exists()
    assert fake_qld.instances == []


def test_tuning_rejects_train_split_without_judgments(tmp_path, raw_dir, fake_qld):
    _write_jsonl(
        raw_dir / "claims_train.jsonl",
        [
            {"id": 3, "claim": "Only unjudged train claim.", "cited_doc_ids": [5], "evidence": {}},
        ],
    )
    output = tmp_path / "no-judgments"
    with pytest.raises(ValueError, match="No judged train"):
        qld_experiments.tune_qld(raw_dir, tmp_path / "index", output, mu_values=[10])
    assert not output.exists()
    assert fake_qld.instances == []
