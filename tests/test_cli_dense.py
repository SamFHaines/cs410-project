import json
from pathlib import Path

import pytest
from conftest import FakeEncoder

from scifact_search import cli
from scifact_search.retrieval import dense


def _write_jsonl(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


@pytest.fixture
def raw_dir(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    _write_jsonl(
        raw / "corpus.jsonl",
        [
            {
                "doc_id": 1,
                "title": "Aspirin",
                "abstract": ["Aspirin reduces fever."],
                "structured": False,
            },
            {
                "doc_id": 2,
                "title": "Statins",
                "abstract": ["Statins lower cholesterol."],
                "structured": False,
            },
            {
                "doc_id": 3,
                "title": "Vitamin D",
                "abstract": ["Vitamin D and bones."],
                "structured": False,
            },
        ],
    )
    evidence = {"1": [{"sentences": [0], "label": "SUPPORT"}]}
    _write_jsonl(
        raw / "claims_train.jsonl",
        [
            {"id": 1, "claim": "Aspirin lowers fever.", "cited_doc_ids": [1], "evidence": evidence},
        ],
    )
    _write_jsonl(
        raw / "claims_dev.jsonl",
        [
            {
                "id": 3,
                "claim": "Statins reduce cholesterol.",
                "cited_doc_ids": [2],
                "evidence": {"2": [{"sentences": [0], "label": "SUPPORT"}]},
            },
            {"id": 12, "claim": "Vitamin D helps bones.", "cited_doc_ids": [], "evidence": {}},
        ],
    )
    _write_jsonl(raw / "claims_test.jsonl", [{"id": 20, "claim": "Unrelated claim."}])
    return raw


@pytest.fixture
def prepared(tmp_path, raw_dir):
    assert (
        cli.main(["prepare", "--raw-dir", str(raw_dir), "--output-dir", str(tmp_path / "prepared")])
        == 0
    )
    return tmp_path / "prepared" / "collection" / "corpus.jsonl"


@pytest.fixture
def fake_loader(monkeypatch):
    model = FakeEncoder(dimension=384)
    monkeypatch.setattr(dense, "load_encoder", lambda config, device=None: model)
    monkeypatch.setattr(
        "scifact_search.dense_indexing.load_encoder", lambda config, device=None: model
    )
    return model


def test_parse_defaults():
    args = cli._parse_args(["run-dense", "--model", "minilm", "--split", "dev"])
    assert args["model_name"] == "minilm" and args["top_k"] == 100 and args["output"] is None
    assert args["index_root"] == Path("indexes/dense") and args["device"] is None

    args = cli._parse_args(["search-dense", "--model", "bge-base", "--query", "x"])
    assert args["top_k"] == 10

    args = cli._parse_args(["index-dense", "--model", "e5-base"])
    assert args["force"] is False and args["batch_size"] == 32


@pytest.mark.parametrize(
    "argv",
    [
        ["index-dense", "--model", "bge"],
        ["index-dense", "--model", "minilm", "--device", "tpu"],
        ["run-dense", "--model", "minilm", "--split", "validation"],
        ["run-dense", "--model", "minilm", "--split", "dev", "--top-k", "0"],
        ["search-dense", "--model", "minilm", "--query", "x", "--top-k", "ten"],
        ["index-dense", "--model", "minilm", "--batch-size", "-4"],
    ],
)
def test_parse_rejects_bad_choices(argv):
    with pytest.raises(SystemExit):
        cli._parse_args(argv)


def test_run_dense_end_to_end(tmp_path, raw_dir, prepared, fake_loader, capsys):
    output = tmp_path / "runs" / "dev.trec"
    argv = [
        "run-dense",
        "--model",
        "minilm",
        "--split",
        "dev",
        "--top-k",
        "2",
        "--raw-dir",
        str(raw_dir),
        "--collection-file",
        str(prepared),
        "--index-root",
        str(tmp_path / "indexes"),
        "--output",
        str(output),
    ]
    assert cli.main(argv) == 0

    lines = output.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4
    assert [line.split()[0] for line in lines] == ["3", "3", "12", "12"]
    assert all(line.split()[5] == "dense-minilm" for line in lines)

    metadata = json.loads((tmp_path / "runs" / "dev.trec.json").read_text())
    assert metadata["split"] == "dev" and metadata["num_queries"] == 2
    assert metadata["index"]["model_id"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert metadata["query_device"] == "cpu"
    assert (tmp_path / "indexes" / "minilm" / "dense-index.json").is_file()

    encodes = len(fake_loader.calls)
    assert cli.main(argv) == 0
    assert len(fake_loader.calls) == encodes + 1  # index reused; only the queries re-encoded


def test_index_and_search_dense(tmp_path, raw_dir, prepared, fake_loader, capsys):
    common = [
        "--model",
        "minilm",
        "--collection-file",
        str(prepared),
        "--index-root",
        str(tmp_path / "indexes"),
    ]
    assert cli.main(["index-dense", *common]) == 0
    assert "Index built" in capsys.readouterr().out
    assert cli.main(["index-dense", *common]) == 0
    assert "already up to date" in capsys.readouterr().out

    assert (
        cli.main(
            ["search-dense", *common, "--raw-dir", str(raw_dir), "--query", "fever", "--top-k", "2"]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["query"] == "fever" and [h["rank"] for h in result["hits"]] == [1, 2]


def test_missing_corpus_exits_with_error(tmp_path, raw_dir, capsys):
    argv = [
        "search-dense",
        "--model",
        "minilm",
        "--query",
        "x",
        "--raw-dir",
        str(raw_dir),
        "--collection-file",
        str(tmp_path / "missing.jsonl"),
    ]
    assert cli.main(argv) == 1
    assert "prepare" in capsys.readouterr().err


def test_unavailable_device_exits_with_error(tmp_path, raw_dir, prepared, capsys):
    import torch

    if torch.cuda.is_available():
        pytest.skip("CUDA is available here")
    argv = [
        "search-dense",
        "--model",
        "minilm",
        "--query",
        "x",
        "--raw-dir",
        str(raw_dir),
        "--collection-file",
        str(prepared),
        "--index-root",
        str(tmp_path / "idx"),
        "--device",
        "cuda",
    ]
    assert cli.main(argv) == 1
    assert "not available" in capsys.readouterr().err
