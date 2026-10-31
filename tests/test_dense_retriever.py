from dataclasses import replace

import numpy as np
import pytest

from scifact_search.dense_indexing import build_dense_index
from scifact_search.retrieval import dense
from scifact_search.retrieval.dense import DenseRetriever, open_dense_retriever

from conftest import FAKE_CONFIG, FakeEncoder, make_abstract, write_corpus


@pytest.fixture
def index_dir(tmp_path, corpus_file, fake_model):
    path, _ = build_dense_index(corpus_file, tmp_path / "fake", FAKE_CONFIG, model=fake_model)
    return path


@pytest.fixture
def retriever(index_dir, abstracts, fake_model):
    return DenseRetriever(index_dir, abstracts, config=FAKE_CONFIG, model=fake_model)


def _ids(hits):
    return [hit.abstract.doc_id for hit in hits]


def test_results_ordered_by_score(retriever):
    hits = retriever.search("fever", top_k=5)
    assert _ids(hits)[0] == "1" and _ids(hits)[-1] == "2"
    scores = [hit.score for hit in hits]
    assert scores == sorted(scores, reverse=True)
    assert scores == [1.0, 0.5, 0.5, 0.5, 0.0]


def test_ties_broken_by_doc_id_string_descending(retriever):
    # Not row order (9, 10, 11) and not numeric descending (11, 10, 9).
    assert _ids(retriever.search("fever", top_k=4)) == ["1", "9", "11", "10"]
    assert _ids(retriever.search("cholesterol", top_k=4)) == ["2", "9", "11", "10"]


@pytest.mark.parametrize("top_k, expected", [(1, 1), (3, 3), (5, 5), (50, 5)])
def test_top_k_count(retriever, top_k, expected):
    assert len(retriever.search("fever", top_k=top_k)) == expected


@pytest.mark.parametrize("top_k", [0, -1, 2.5, True])
def test_invalid_top_k(retriever, top_k):
    with pytest.raises(ValueError):
        retriever.search("fever", top_k=top_k)


def test_blank_query_returns_nothing(retriever):
    assert retriever.search("   ") == []


def test_query_prefix_applied(retriever, fake_model):
    retriever.search("fever")
    assert fake_model.calls[-1]["texts"] == ["q: fever"]


def test_hits_carry_abstracts(retriever, abstracts):
    hit = retriever.search("fever", top_k=1)[0]
    assert hit.abstract is abstracts["1"]


def test_batch_search_matches_search(index_dir, abstracts, fake_model):
    batch = DenseRetriever(index_dir, abstracts, config=FAKE_CONFIG, model=fake_model)
    single = DenseRetriever(index_dir, abstracts, config=FAKE_CONFIG, model=fake_model)
    queries = ["fever", "cholesterol", "", "fever"]
    results = batch.batch_search(queries, top_k=3)
    assert results == [single.search(q, top_k=3) for q in queries]


def test_batch_search_encodes_each_query_once(retriever, fake_model):
    calls_before = len(fake_model.calls)
    retriever.batch_search(["fever", "fever", "cholesterol", " "], top_k=2)
    assert len(fake_model.calls) == calls_before + 1
    assert fake_model.calls[-1]["texts"] == ["q: fever", "q: cholesterol"]


def test_batch_search_accepts_generator(retriever):
    results = retriever.batch_search((q for q in ["fever", "cholesterol"]), top_k=1)
    assert [_ids(hits) for hits in results] == [["1"], ["2"]]


def test_batch_search_rejects_single_string(retriever):
    with pytest.raises(ValueError, match="sequence"):
        retriever.batch_search("fever")


def test_score_documents_matches_search(retriever):
    hits = retriever.search("cholesterol", top_k=5)
    scores = retriever.score_documents("cholesterol", [h.abstract.doc_id for h in hits])
    assert scores == {h.abstract.doc_id: h.score for h in hits}


def test_score_documents_any_subset(retriever):
    assert retriever.score_documents("fever", ["2", "1"]) == {"2": 0.0, "1": 1.0}


def test_score_documents_errors(retriever):
    with pytest.raises(ValueError, match="Unknown"):
        retriever.score_documents("fever", ["1", "999"])
    with pytest.raises(ValueError, match="blank"):
        retriever.score_documents(" ", ["1"])


def test_unnormalized_model_keeps_raw_dot_product(retriever):
    assert retriever.search("cholesterol", top_k=1)[0].score == 2.0


def test_normalized_model_gives_cosine(tmp_path, corpus_file, abstracts, fake_model):
    config = replace(FAKE_CONFIG, normalize=True)
    path, _ = build_dense_index(corpus_file, tmp_path / "norm", config, model=fake_model)
    retriever = DenseRetriever(path, abstracts, config=config, model=fake_model)
    top = retriever.search("cholesterol", top_k=1)[0]
    assert top.abstract.doc_id == "2" and np.isclose(top.score, 1.0)


def test_stale_config_rejected(index_dir, abstracts, fake_model):
    with pytest.raises(ValueError, match="query_prefix"):
        DenseRetriever(index_dir, abstracts, config=replace(FAKE_CONFIG, query_prefix="x"),
                       model=fake_model)


def test_abstract_ids_mismatch_rejected(index_dir, abstracts, fake_model):
    fewer = {k: v for k, v in abstracts.items() if k != "2"}
    with pytest.raises(ValueError, match="ids differ"):
        DenseRetriever(index_dir, fewer, config=FAKE_CONFIG, model=fake_model)


def test_changed_text_rejected(index_dir, abstracts, fake_model):
    edited = dict(abstracts)
    edited["1"] = make_abstract("1", "Aspirin", "Aspirin does something else.")
    with pytest.raises(ValueError, match="prepare"):
        DenseRetriever(index_dir, edited, config=FAKE_CONFIG, model=fake_model)


def test_closed_retriever_raises(retriever):
    with retriever:
        retriever.search("fever")
    with pytest.raises(RuntimeError):
        retriever.search("fever")
    with pytest.raises(RuntimeError):
        retriever.score_documents("fever", ["1"])


def test_properties(retriever):
    assert retriever.num_documents == 5
    assert retriever.device == "cpu"
    assert retriever.config is FAKE_CONFIG
    assert retriever.manifest["name"] == "fake"


def test_open_dense_retriever_builds_then_loads_with_one_model(
        tmp_path, corpus_file, abstracts, fake_model, monkeypatch):
    loads = []

    def fake_load(config, device=None):
        loads.append(config.name)
        return fake_model

    monkeypatch.setattr(dense, "get_encoder_config", lambda name: FAKE_CONFIG)
    monkeypatch.setattr(dense, "load_encoder", fake_load)

    with open_dense_retriever(corpus_file, tmp_path / "root", abstracts, "fake") as retriever:
        assert _ids(retriever.search("fever", top_k=1)) == ["1"]
    assert loads == ["fake"]
    assert (tmp_path / "root" / "fake" / "dense-index.json").is_file()


def test_open_dense_retriever_detects_stale_prepared_corpus(tmp_path, abstracts, fake_model,
                                                             monkeypatch):
    monkeypatch.setattr(dense, "get_encoder_config", lambda name: FAKE_CONFIG)
    edited = dict(abstracts)
    edited["1"] = make_abstract("1", "Aspirin", "Changed in raw data.")
    corpus = write_corpus(tmp_path / "corpus.jsonl", abstracts)

    with pytest.raises(ValueError, match="Re-run prepare"):
        open_dense_retriever(corpus, tmp_path / "root", edited, "fake", model=fake_model)
    assert not (tmp_path / "root").exists()
