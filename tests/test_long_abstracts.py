import json

import numpy as np
import pytest
from conftest import FAKE_CONFIG, FakeEncoder, make_abstract, write_corpus

from scifact_search import cli
from scifact_search.dataset import SciFactDataset
from scifact_search.dense_indexing import fingerprint, load_dense_index, texts_sha256
from scifact_search.export import _render_document
from scifact_search.long_abstracts import (
    PassageRetriever,
    claim_subsets,
    compare_runs,
    open_passage_retriever,
    read_ranking,
    sign_test,
    split_into_passages,
    truncation_points,
)
from scifact_search.retrieval import dense
from scifact_search.retrieval.encoders import (
    ABLATION_CONFIGS,
    ENCODER_CONFIGS,
    get_encoder_config,
)


def fake_tokenizer(text, **kwargs):
    return {"input_ids": ["[CLS]", *text.split(), "[SEP]"]}


LONG = make_abstract(
    "1",
    "Long",
    "alpha beta gamma.",
    "delta epsilon zeta.",
    "eta theta iota.",
    "kappa lambda mu.",
    "nu xi omicron.",
)
SHORT = make_abstract("2", "Short", "one two.")
EDGE = make_abstract("3", "Edge", "a b c.", "d e f.", "g h i.", "j k l.")


@pytest.fixture
def long_abstracts():
    return {a.doc_id: a for a in (LONG, SHORT, EDGE)}


@pytest.fixture
def passage_model(long_abstracts):
    head = [0.0, 0.0, 1.0]
    vectors = {
        "d: " + _render_document(LONG): head,
        "d: " + _render_document(SHORT): [0.5, 0.0, 0.0],
        "d: " + _render_document(EDGE): [0.0, 0.1, 0.0],
        "d: Long alpha beta gamma. delta epsilon zeta.": head,
        "d: Long eta theta iota. kappa lambda mu.": head,
        "d: Long nu xi omicron.": [1.0, 0.0, 0.0],
        "d: Edge a b c. d e f.": [0.0, 0.1, 0.0],
        "d: Edge g h i. j k l.": [0.0, 0.1, 0.0],
        "q: needle": [1.0, 0.0, 0.0],
    }
    model = FakeEncoder(vectors)
    model.tokenizer = fake_tokenizer
    return model


@pytest.fixture
def opened(tmp_path, long_abstracts, passage_model, monkeypatch):
    monkeypatch.setattr(dense, "get_encoder_config", lambda name: FAKE_CONFIG)
    corpus = write_corpus(tmp_path / "corpus.jsonl", long_abstracts)

    def open_mode(mode, window=2):
        return open_passage_retriever(
            corpus,
            tmp_path / "dense",
            tmp_path / "passages",
            long_abstracts,
            "fake",
            mode=mode,
            window=window,
            model=passage_model,
        )

    return open_mode


def test_split_into_passages():
    assert split_into_passages(LONG, 2) == [
        "Long alpha beta gamma. delta epsilon zeta.",
        "Long eta theta iota. kappa lambda mu.",
        "Long nu xi omicron.",
    ]
    assert split_into_passages(LONG, 2, num_sentences=3) == [
        "Long alpha beta gamma. delta epsilon zeta.",
        "Long eta theta iota.",
    ]


def test_single_passage_equals_rendered_document():
    abstract = make_abstract("4", "  Spaced   title ", "One  sentence.", " Two. ")
    assert split_into_passages(abstract, 5) == [_render_document(abstract)]


def test_abstract_without_sentences_is_its_title():
    assert split_into_passages(make_abstract("5", "Only a title"), 3) == ["Only a title"]


def test_window_must_be_positive():
    with pytest.raises(ValueError):
        split_into_passages(LONG, 0)


def test_truncation_points_use_strict_limit_and_cut_sentence(long_abstracts, passage_model):
    assert len(fake_tokenizer("d: " + _render_document(EDGE))["input_ids"]) == 16
    assert len(fake_tokenizer("d: " + _render_document(LONG))["input_ids"]) == 19
    assert truncation_points(passage_model, FAKE_CONFIG, long_abstracts) == {"1": 4}


def test_cut_in_first_sentence_keeps_one_sentence_in_head(tmp_path, passage_model, monkeypatch):
    first = make_abstract("6", "Wide", " ".join(f"w{i}" for i in range(20)), "tail sentence.")
    abstracts = {"6": first, "2": SHORT}
    assert truncation_points(passage_model, FAKE_CONFIG, abstracts) == {"6": 0}

    monkeypatch.setattr(dense, "get_encoder_config", lambda name: FAKE_CONFIG)
    corpus = write_corpus(tmp_path / "corpus.jsonl", abstracts)
    retriever, _ = open_passage_retriever(
        corpus,
        tmp_path / "dense",
        tmp_path / "passages",
        abstracts,
        "fake",
        mode="long-head",
        window=2,
        model=passage_model,
    )
    retriever.close()
    _, passage_ids, manifest = load_dense_index(tmp_path / "passages" / "fake" / "w2-head")
    head = [("6#0", "Wide " + " ".join(f"w{i}" for i in range(20)))]
    assert passage_ids == ["6#0"] and manifest["texts_sha256"] == texts_sha256(head)


def test_long_mode_recovers_text_past_the_cut(opened):
    retriever, points = opened("long")
    with retriever:
        hits = retriever.search("needle", top_k=3)
        assert points == {"1": 4}
        assert [h.abstract.doc_id for h in hits] == ["1", "2", "3"]
        assert hits[0].score == pytest.approx(1.0)
        assert retriever.num_split_documents == 1
        assert retriever.num_units == 3 + 2


def test_long_head_control_only_sees_text_before_the_cut(opened, passage_model):
    retriever, _ = opened("long-head")
    with retriever:
        hits = retriever.search("needle", top_k=3)
    assert [h.abstract.doc_id for h in hits] == ["2", "3", "1"]
    encoded = {t for call in passage_model.calls for t in call["texts"]}
    assert "d: Long alpha beta gamma. delta epsilon zeta." in encoded
    assert "d: Long eta theta iota. kappa lambda mu." in encoded
    assert "d: Long eta theta iota. kappa lambda mu. nu xi omicron." not in encoded


def test_all_mode_splits_every_abstract(opened):
    retriever, _ = opened("all")
    with retriever:
        assert retriever.num_split_documents == 3
        assert retriever.num_units == 3 + 1 + 2
        assert retriever.search("needle", top_k=1)[0].abstract.doc_id == "1"


def test_unsplit_documents_keep_whole_abstract_scores(opened):
    retriever, _ = opened("long")
    with retriever:
        scores = retriever.document_scores("needle")
        whole = retriever.whole.score_documents("needle", ["2", "3"])
    assert scores[1] == whole["2"] and scores[2] == whole["3"]


def test_passage_indexes_live_under_their_own_root(opened, tmp_path):
    for mode in ("long", "long-head"):
        retriever, _ = opened(mode)
        retriever.close()
    assert (tmp_path / "passages" / "fake" / "w2-full" / "embeddings.npy").is_file()
    assert (tmp_path / "passages" / "fake" / "w2-head" / "embeddings.npy").is_file()
    assert sorted(p.name for p in (tmp_path / "dense").iterdir()) == ["fake"]


def test_passage_index_must_match_passages(opened, tmp_path, long_abstracts):
    retriever, _ = opened("long")
    with pytest.raises(ValueError, match="does not match"):
        PassageRetriever(
            retriever.whole,
            tmp_path / "passages" / "fake" / "w2-full",
            [("1#0", "something else")],
            {"1"},
            long_abstracts,
        )


def test_unknown_mode_rejected(opened):
    with pytest.raises(ValueError, match="Unknown mode"):
        opened("middle")


def test_sign_test():
    assert sign_test(0, 0) == 1.0
    assert sign_test(5, 0) == pytest.approx(2 / 32)
    assert sign_test(3, 3) == 1.0
    assert sign_test(1, 9) == pytest.approx(2 * 11 / 1024)


def test_read_ranking_orders_by_rank(tmp_path):
    run = tmp_path / "r.trec"
    run.write_text("3 Q0 b 2 0.5 t\n3 Q0 a 1 0.9 t\n5 Q0 c 1 0.1 t\n", encoding="utf-8")
    assert read_ranking(run) == {"3": ["a", "b"], "5": ["c"]}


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
                "doc_id": int(a.doc_id),
                "title": a.title,
                "abstract": [s.text for s in a.sentences],
                "structured": False,
            }
            for a in (LONG, SHORT, EDGE)
        ],
    )

    def ev(*sentences):
        return [{"sentences": list(sentences), "label": "SUPPORT"}]

    _write_jsonl(
        raw / "claims_dev.jsonl",
        [
            {"id": 3, "claim": "Past the cut.", "cited_doc_ids": [1], "evidence": {"1": ev(4)}},
            {"id": 5, "claim": "Short only.", "cited_doc_ids": [2], "evidence": {"2": ev(0)}},
            {"id": 7, "claim": "Both sides.", "cited_doc_ids": [1], "evidence": {"1": ev(0, 4)}},
            {"id": 9, "claim": "Before the cut.", "cited_doc_ids": [1], "evidence": {"1": ev(1)}},
        ],
    )
    _write_jsonl(
        raw / "claims_train.jsonl",
        [
            {"id": 1, "claim": "Train.", "cited_doc_ids": [2], "evidence": {"2": ev(0)}},
        ],
    )
    _write_jsonl(raw / "claims_test.jsonl", [{"id": 20, "claim": "Test."}])
    return raw


def test_claim_subsets(raw_dir):
    dataset = SciFactDataset(raw_dir)
    from scifact_search.evaluation import evaluation_qrels

    subsets = claim_subsets(dataset.claims["dev"], evaluation_qrels(dataset, "dev"), {"1": 4})
    assert subsets == {
        "all": {"3", "5", "7", "9"},
        "no_long_relevant": {"5"},
        "any_long_relevant": {"3", "7", "9"},
        "some_evidence_past_cut": {"3", "7"},
        "all_evidence_past_cut": {"3"},
        "all_evidence_after_cut_sentence": set(),
        "all_evidence_before_cut": {"9"},
    }
    later = claim_subsets(dataset.claims["dev"], evaluation_qrels(dataset, "dev"), {"1": 3})
    assert later["all_evidence_after_cut_sentence"] == {"3"}
    assert later["all_evidence_past_cut"] == {"3"}


INDEX = {"model_id": "m", "max_seq_length": 16, "document_prefix": "d: ", "texts_sha256": "x"}


def _write_run(path, ranking, **sidecar):
    lines = [
        f"{q} Q0 {d} {r} {10 - r} t"
        for q, docs in ranking.items()
        for r, d in enumerate(docs, start=1)
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.with_name(path.name + ".json").write_text(
        json.dumps({"split": "dev", "index": INDEX, **sidecar}), encoding="utf-8"
    )
    return path


def test_compare_runs(tmp_path, raw_dir):
    dataset = SciFactDataset(raw_dir)
    baseline = _write_run(
        tmp_path / "base.trec", {"3": ["2", "1"], "5": ["2"], "7": ["1"], "9": ["2", "3", "1"]}
    )
    split = _write_run(
        tmp_path / "long.trec",
        {"3": ["1", "2"], "5": ["1", "2"], "7": ["1"], "9": ["2", "3", "1"]},
        truncation_points={"1": 4},
    )
    rows = {r["subset"]: r for r in compare_runs(baseline, [split], dataset, "dev")}

    assert rows["all"]["num_claims"] == 4
    assert (rows["all"]["wins"], rows["all"]["ties"], rows["all"]["losses"]) == (1, 2, 1)
    assert rows["all_evidence_past_cut"]["num_claims"] == 1
    assert rows["all_evidence_past_cut"]["diff"] > 0
    assert rows["no_long_relevant"]["diff"] < 0
    assert rows["no_long_relevant"]["run_long_nonrelevant_top10"] == 1.0
    assert rows["no_long_relevant"]["baseline_long_nonrelevant_top10"] == 0.0


def test_compare_runs_checks_runs_agree(tmp_path, raw_dir):
    dataset = SciFactDataset(raw_dir)
    base = _write_run(tmp_path / "base.trec", {"3": ["1"]})
    with pytest.raises(ValueError, match="run-dense-split"):
        compare_runs(base, [base], dataset, "dev")

    a = _write_run(tmp_path / "a.trec", {"3": ["1"]}, truncation_points={"1": 4})
    b = _write_run(tmp_path / "b.trec", {"3": ["1"]}, truncation_points={"1": 3})
    with pytest.raises(ValueError, match="different truncation points"):
        compare_runs(base, [a, b], dataset, "dev")

    other = _write_run(tmp_path / "other.trec", {"3": ["1"]}, truncation_points={"1": 4})
    sidecar = json.loads(other.with_name("other.trec.json").read_text())
    sidecar["index"] = {**INDEX, "model_id": "other"}
    other.with_name("other.trec.json").write_text(json.dumps(sidecar))
    with pytest.raises(ValueError, match="different model"):
        compare_runs(base, [a, other], dataset, "dev")

    train = _write_run(tmp_path / "train.trec", {"3": ["1"]}, truncation_points={"1": 4})
    sidecar = json.loads(train.with_name("train.trec.json").read_text())
    sidecar["split"] = "train"
    train.with_name("train.trec.json").write_text(json.dumps(sidecar))
    with pytest.raises(ValueError, match="split 'train'"):
        compare_runs(base, [train], dataset, "dev")


def test_ablation_configs():
    assert not ENCODER_CONFIGS.keys() & ABLATION_CONFIGS.keys()
    assert all(key == config.name for key, config in ABLATION_CONFIGS.items())
    bge = get_encoder_config("bge-base-noprefix")
    assert bge.query_prefix == "" and bge.model_id == ENCODER_CONFIGS["bge-base"].model_id
    e5 = get_encoder_config("e5-base-noprefix")
    assert e5.query_prefix == "" and e5.document_prefix == ""
    e5_query = get_encoder_config("e5-base-noqueryprefix")
    assert e5_query.query_prefix == "" and e5_query.document_prefix == "passage: "


def test_fingerprint_keys():
    assert set(fingerprint(FAKE_CONFIG, "hash")) == {
        "format_version",
        "texts_sha256",
        "name",
        "model_id",
        "revision",
        "max_seq_length",
        "dimension",
        "query_prefix",
        "document_prefix",
        "normalize",
    }


def test_run_dense_split_cli(tmp_path, raw_dir, passage_model, monkeypatch):
    monkeypatch.setattr(dense, "get_encoder_config", lambda name: FAKE_CONFIG)
    monkeypatch.setattr(dense, "load_encoder", lambda config, device=None: passage_model)
    prepared = tmp_path / "prepared"
    assert cli.main(["prepare", "--raw-dir", str(raw_dir), "--output-dir", str(prepared)]) == 0
    output = tmp_path / "run.trec"
    assert (
        cli.main(
            [
                "run-dense-split",
                "--model",
                "minilm",
                "--split",
                "dev",
                "--mode",
                "long",
                "--window",
                "2",
                "--raw-dir",
                str(raw_dir),
                "--collection-file",
                str(prepared / "collection" / "corpus.jsonl"),
                "--index-root",
                str(tmp_path / "dense"),
                "--passage-root",
                str(tmp_path / "passages"),
                "--output",
                str(output),
            ]
        )
        == 0
    )

    metadata = json.loads(output.with_name("run.trec.json").read_text())
    assert metadata["mode"] == "long" and metadata["window"] == 2
    assert metadata["truncation_points"] == {"1": 4}
    assert metadata["index"]["model_id"] == "fake/model"
    assert metadata["passage_index"]["num_documents"] == 3 + 1 + 2
    assert len(output.read_text().splitlines()) == 4 * 3
    assert np.isfinite([float(line.split()[4]) for line in output.read_text().splitlines()]).all()
