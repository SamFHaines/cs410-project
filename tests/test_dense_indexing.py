import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from conftest import FAKE_CONFIG, FakeEncoder

from scifact_search.dense_indexing import (
    DENSE_MANIFEST,
    DOC_IDS_FILE,
    EMBEDDINGS_FILE,
    build_dense_index,
    index_status,
    load_dense_index,
    read_collection,
)


def _leftovers(index_dir):
    return [p.name for p in index_dir.parent.iterdir() if p.name.startswith(".")]


def test_build_writes_index_files(tmp_path, corpus_file, fake_model):
    index_dir = tmp_path / "dense" / "fake"
    path, rebuilt = build_dense_index(corpus_file, index_dir, FAKE_CONFIG, model=fake_model)

    assert rebuilt and path == index_dir.resolve()
    embeddings, doc_ids, manifest = load_dense_index(index_dir)
    assert doc_ids == ["1", "2", "9", "10", "11"]
    assert embeddings.dtype == np.float32 and embeddings.shape == (5, 3)
    assert np.allclose(embeddings[0], [1, 0, 0])
    assert manifest["model_id"] == "fake/model"
    assert manifest["document_prefix"] == "d: " and manifest["query_prefix"] == "q: "
    assert manifest["num_documents"] == 5 and manifest["normalize"] is False
    assert "versions" in manifest and manifest["device"] == "cpu"
    assert all(text.startswith("d: ") for text in fake_model.calls[0]["texts"])
    assert _leftovers(index_dir) == []


def test_second_build_is_a_noop(tmp_path, corpus_file, fake_model):
    index_dir = tmp_path / "fake"
    build_dense_index(corpus_file, index_dir, FAKE_CONFIG, model=fake_model)
    _, rebuilt = build_dense_index(corpus_file, index_dir, FAKE_CONFIG, model=fake_model)

    assert not rebuilt
    assert len(fake_model.calls) == 1
    assert index_status(index_dir, FAKE_CONFIG, corpus_file) == "current"


@pytest.mark.parametrize(
    "change",
    [
        {"document_prefix": "passage: "},
        {"query_prefix": ""},
        {"max_seq_length": 32},
        {"model_id": "fake/other"},
        {"normalize": True},
    ],
)
def test_rebuilds_when_config_changes(tmp_path, corpus_file, fake_model, change):
    index_dir = tmp_path / "fake"
    build_dense_index(corpus_file, index_dir, FAKE_CONFIG, model=fake_model)
    assert (index_dir / DENSE_MANIFEST).is_file()

    changed = replace(FAKE_CONFIG, **change)
    assert index_status(index_dir, changed, corpus_file) == "stale"
    _, rebuilt = build_dense_index(corpus_file, index_dir, changed, model=fake_model)

    assert rebuilt
    _, _, manifest = load_dense_index(index_dir)
    key, value = next(iter(change.items()))
    assert manifest[key] == value
    assert _leftovers(index_dir) == []


def test_rebuilds_when_corpus_changes(tmp_path, corpus_file, fake_model):
    index_dir = tmp_path / "fake"
    build_dense_index(corpus_file, index_dir, FAKE_CONFIG, model=fake_model)

    lines = corpus_file.read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[0])
    record["contents"] += " edited"
    lines[0] = json.dumps(record)
    corpus_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    assert index_status(index_dir, FAKE_CONFIG, corpus_file) == "stale"
    _, rebuilt = build_dense_index(corpus_file, index_dir, FAKE_CONFIG, model=fake_model)
    assert rebuilt


def test_force_rebuilds(tmp_path, corpus_file, fake_model):
    index_dir = tmp_path / "fake"
    build_dense_index(corpus_file, index_dir, FAKE_CONFIG, model=fake_model)
    _, rebuilt = build_dense_index(
        corpus_file, index_dir, FAKE_CONFIG, model=fake_model, force=True
    )
    assert rebuilt and len(fake_model.calls) == 2


@pytest.mark.parametrize("damage", ["delete_embeddings", "delete_doc_ids", "truncate_ids"])
def test_damaged_index_is_stale(tmp_path, corpus_file, fake_model, damage):
    index_dir = tmp_path / "fake"
    build_dense_index(corpus_file, index_dir, FAKE_CONFIG, model=fake_model)
    if damage == "delete_embeddings":
        (index_dir / EMBEDDINGS_FILE).unlink()
    elif damage == "delete_doc_ids":
        (index_dir / DOC_IDS_FILE).unlink()
    else:
        (index_dir / DOC_IDS_FILE).write_text(json.dumps(["1"]), encoding="utf-8")

    assert index_status(index_dir, FAKE_CONFIG, corpus_file) == "stale"
    with pytest.raises(ValueError, match="--force"):
        load_dense_index(index_dir)
    _, rebuilt = build_dense_index(corpus_file, index_dir, FAKE_CONFIG, model=fake_model)
    assert rebuilt
    load_dense_index(index_dir)


def test_failed_build_keeps_old_index_and_cleans_up(tmp_path, corpus_file, fake_model):
    index_dir = tmp_path / "fake"
    build_dense_index(corpus_file, index_dir, FAKE_CONFIG, model=fake_model)

    class Exploding(FakeEncoder):
        def encode(self, *args, **kwargs):
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        build_dense_index(corpus_file, index_dir, FAKE_CONFIG, model=Exploding(), force=True)

    assert index_status(index_dir, FAKE_CONFIG, corpus_file) == "current"
    assert _leftovers(index_dir) == []


def test_failed_swap_restores_old_index(tmp_path, corpus_file, fake_model, monkeypatch):
    index_dir = tmp_path / "fake"
    build_dense_index(corpus_file, index_dir, FAKE_CONFIG, model=fake_model)
    real_rename = Path.rename

    def failing_rename(self, target):
        if self.name.startswith(".fake.tmp-"):
            raise OSError("simulated")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", failing_rename)
    with pytest.raises(RuntimeError, match="another index-dense"):
        build_dense_index(corpus_file, index_dir, FAKE_CONFIG, model=fake_model, force=True)
    monkeypatch.undo()

    assert index_status(index_dir, FAKE_CONFIG, corpus_file) == "current"
    assert _leftovers(index_dir) == []


def test_refuses_to_overwrite_non_index_directory(tmp_path, corpus_file, fake_model):
    index_dir = tmp_path / "fake"
    index_dir.mkdir()
    (index_dir / "notes.txt").write_text("keep me", encoding="utf-8")

    with pytest.raises(ValueError, match="Refusing"):
        build_dense_index(corpus_file, index_dir, FAKE_CONFIG, model=fake_model)
    assert (index_dir / "notes.txt").read_text(encoding="utf-8") == "keep me"


def test_empty_existing_directory_is_allowed(tmp_path, corpus_file, fake_model):
    index_dir = tmp_path / "fake"
    index_dir.mkdir()
    _, rebuilt = build_dense_index(corpus_file, index_dir, FAKE_CONFIG, model=fake_model)
    assert rebuilt and (index_dir / DENSE_MANIFEST).is_file()


def test_missing_index(tmp_path, corpus_file):
    assert index_status(tmp_path / "nope", FAKE_CONFIG, corpus_file) == "missing"
    with pytest.raises(FileNotFoundError, match="index-dense"):
        load_dense_index(tmp_path / "nope")


@pytest.mark.parametrize(
    "content, message",
    [
        ("", "empty"),
        ("not json\n", "Malformed"),
        ('{"id": 1, "contents": "x"}\n', "string"),
        ('{"id": "1", "contents": "x"}\n{"id": "1", "contents": "y"}\n', "twice"),
    ],
)
def test_malformed_corpus(tmp_path, content, message):
    path = tmp_path / "corpus.jsonl"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        read_collection(path)


def test_missing_corpus_mentions_prepare(tmp_path):
    with pytest.raises(FileNotFoundError, match="prepare"):
        read_collection(tmp_path / "missing.jsonl")
