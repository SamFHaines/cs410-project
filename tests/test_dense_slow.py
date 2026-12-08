import numpy as np
import pytest
from conftest import make_abstract, write_corpus

from scifact_search.retrieval.dense import open_dense_retriever


@pytest.mark.slow
def test_minilm_end_to_end(tmp_path):
    abstracts = {
        a.doc_id: a
        for a in [
            make_abstract("1", "Aspirin and fever", "Aspirin reduces fever in adults."),
            make_abstract("2", "Statin therapy", "Statins lower LDL cholesterol levels."),
            make_abstract("3", "Bone density", "Vitamin D supplementation and bone health."),
        ]
    }
    corpus = write_corpus(tmp_path / "corpus.jsonl", abstracts)
    claims = [
        "Statins reduce cholesterol.",
        "Aspirin lowers body temperature.",
        "Vitamin D improves bones.",
    ]

    with open_dense_retriever(
        corpus, tmp_path / "idx", abstracts, "minilm", device="cpu"
    ) as retriever:
        batch = retriever.batch_search(claims, top_k=3)
    with open_dense_retriever(
        corpus, tmp_path / "idx", abstracts, "minilm", device="cpu"
    ) as retriever:
        single = [retriever.search(claim, top_k=3) for claim in claims]

    assert [hits[0].abstract.doc_id for hits in batch] == ["2", "1", "3"]
    for b, s in zip(batch, single):
        assert [h.abstract.doc_id for h in b] == [h.abstract.doc_id for h in s]
        assert np.allclose([h.score for h in b], [h.score for h in s], atol=1e-5)
