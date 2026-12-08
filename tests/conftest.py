import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from scifact_search.export import _render_document
from scifact_search.models import Abstract, Sentence
from scifact_search.retrieval.encoders import EncoderConfig


class FakeEncoder:
    """Deterministic stand-in for SentenceTransformer.encode.

    Vectors are looked up by the full prompted text; unknown texts get a hash-based vector.
    `default_prompt` mimics a model whose config sets `default_prompt_name`: it is applied only
    when `prompt` is None, like sentence-transformers.
    """

    def __init__(self, vectors=None, *, dimension=3, device="cpu", default_prompt=None):
        self.vectors = dict(vectors or {})
        self.dimension = dimension
        self.device = device
        self.default_prompt = default_prompt
        self.calls = []

    def encode(
        self,
        sentences,
        *,
        prompt=None,
        batch_size=32,
        normalize_embeddings=False,
        convert_to_numpy=True,
        show_progress_bar=False,
    ):
        if prompt is None and self.default_prompt is not None:
            prompt = self.default_prompt
        texts = [(prompt or "") + s for s in sentences]
        self.calls.append(
            {"texts": texts, "batch_size": batch_size, "normalize": normalize_embeddings}
        )
        out = np.array([self._vector(t) for t in texts], dtype=np.float32).reshape(
            len(texts), self.dimension
        )
        if normalize_embeddings:
            out /= np.linalg.norm(out, axis=1, keepdims=True)
        return out

    def _vector(self, text):
        if text in self.vectors:
            return self.vectors[text]
        seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "little")
        return np.random.default_rng(seed).uniform(0.01, 1.0, self.dimension)


FAKE_CONFIG = EncoderConfig(
    name="fake",
    model_id="fake/model",
    max_seq_length=16,
    dimension=3,
    revision="0" * 40,
    query_prefix="q: ",
    document_prefix="d: ",
    normalize=False,
)


def make_abstract(doc_id, title, *sentences):
    return Abstract(
        doc_id=doc_id,
        title=title,
        sentences=tuple(Sentence(i, s) for i, s in enumerate(sentences)),
        structured=False,
    )


def write_corpus(path: Path, abstracts) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for abstract in sorted(abstracts.values(), key=lambda a: int(a.doc_id)):
            f.write(
                json.dumps({"id": abstract.doc_id, "contents": _render_document(abstract)}) + "\n"
            )
    return path


@pytest.fixture
def abstracts():
    # Docs 9, 10 and 11 get identical vectors so tie-breaking is observable; their ids differ in
    # length so string order (9, 11, 10 descending) differs from numeric and row order.
    docs = [
        make_abstract("1", "Aspirin", "Aspirin reduces fever."),
        make_abstract("2", "Statins", "Statins lower cholesterol."),
        make_abstract("9", "Tie nine", "Same vector."),
        make_abstract("10", "Tie ten", "Same vector."),
        make_abstract("11", "Tie eleven", "Same vector."),
    ]
    return {a.doc_id: a for a in docs}


@pytest.fixture
def corpus_file(tmp_path, abstracts):
    return write_corpus(tmp_path / "prepared" / "corpus.jsonl", abstracts)


@pytest.fixture
def fake_model(abstracts):
    doc_vectors = {
        "1": [1, 0, 0],
        "2": [0, 1, 0],
        "9": [0.5, 0.5, 0],
        "10": [0.5, 0.5, 0],
        "11": [0.5, 0.5, 0],
    }
    vectors = {"d: " + _render_document(abstracts[d]): v for d, v in doc_vectors.items()}
    vectors["q: fever"] = [1, 0, 0]
    vectors["q: cholesterol"] = [0, 2, 0]
    return FakeEncoder(vectors)
