"""Offline LLM pipeline tests and opt-in live SciFact smoke checks.

From the project root: python -m pytest tests/test_llm_fact_check.py
For the live cases: python -m pytest -m slow tests/test_llm_fact_check.py
The live checks read OPENAI_API_KEY from the project .env and make up to five
assessments. The hybrid check opens the project's indexes (building if needed).
Set CS410_INDEX_ROOT to use a local index cache outside a synced project.
"""

import json
import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from openai import AuthenticationError, OpenAI, OpenAIError
from pydantic import ValidationError

from scifact_search.llm_fact_check import (
    AbstractAssessment,
    _build_prompt,
    assess_abstract,
    verify_claim,
)
from scifact_search.models import Abstract, SearchHit, Sentence
from scifact_search.retrieval.base import Retriever

ROOT = Path(__file__).resolve().parents[1]
MODEL = "gpt-6.1-terra"


@pytest.fixture
def paper():
    # Sparse indices and identical text expose positional or text-based lookups.
    return Abstract(
        "A", "First study", (Sentence(0, "Repeated."), Sentence(4, "Repeated.")), False
    )


def reply(stance, indices):
    assessment = AbstractAssessment(
        stance=stance,
        sentence_indices=indices,
        explanation="  An explanation.  ",
    )
    return SimpleNamespace(status="completed", output_parsed=assessment)


@pytest.mark.parametrize(
    "overrides",
    [
        {"stance": "UNKNOWN"},
        {"stance": "support"},
        {"sentence_indices": []},
        {"stance": "CONTRADICT", "sentence_indices": []},
        {"stance": "NEI"},
        {"sentence_indices": [-1]},
        {"sentence_indices": ["1"]},
        {"sentence_indices": [1.0]},
        {"sentence_indices": [True]},
        {"explanation": "  "},
        {"doc_id": "unexpected"},
    ],
)
def test_invalid_model_payload(overrides):
    payload = {"stance": "SUPPORT", "sentence_indices": [1], "explanation": "Evidence."}
    with pytest.raises(ValidationError):
        AbstractAssessment.model_validate_json(json.dumps(payload | overrides))


@pytest.mark.parametrize("missing", ["stance", "sentence_indices", "explanation"])
def test_model_requires_each_field(missing):
    payload = {
        "stance": "NEI",
        "sentence_indices": [],
        "explanation": "Missing outcome.",
    }
    del payload[missing]
    with pytest.raises(ValidationError):
        AbstractAssessment.model_validate(payload)


def test_prompt_modes_share_the_unanswered_target(paper):
    claim = "A claim about the first study."
    zero = _build_prompt(claim, paper)
    few = _build_prompt(claim, paper, use_examples=True)
    zero_prefix, target = zero.split("TARGET\n")
    few_prefix, few_target = few.split("TARGET\n")
    assert target == few_target
    assert claim in target and paper.title in target
    assert [
        line.strip() for line in target.splitlines() if line.lstrip().startswith("[")
    ] == [
        '[0] "Repeated."',
        '[4] "Repeated."',
    ]
    assert "Response:" not in target and "EXAMPLE" not in zero_prefix
    examples = few_prefix.split("EXAMPLE ")[1:]
    answers = [
        AbstractAssessment.model_validate_json(example.split("Response:")[1].strip())
        for example in examples
    ]
    assert sorted(answer.stance for answer in answers) == [
        "CONTRADICT",
        "NEI",
        "SUPPORT",
    ]


@pytest.mark.parametrize(
    ("stance", "indices", "expected"),
    [
        ("SUPPORT", [4, 0, 4], (0, 4)),
        ("CONTRADICT", [4], (4,)),
        ("NEI", [], ()),
    ],
)
def test_assessment_resolves_exact_source_sentences(paper, stance, indices, expected):
    client = Mock()
    client.responses.parse.return_value = reply(stance, indices)
    result = assess_abstract(
        "Claim", paper, client, MODEL, effort="low", use_examples=True
    )
    client.responses.parse.assert_called_once_with(
        input=_build_prompt("Claim", paper, True),
        model=MODEL,
        reasoning={"effort": "low"},
        text_format=AbstractAssessment,
    )
    assert result["stance"] == stance and result["explanation"] == "An explanation."
    assert isinstance(result["evidence"], tuple)
    assert tuple(s.index for s in result["evidence"]) == expected
    by_index = {s.index: s for s in paper.sentences}
    assert all(sentence is by_index[sentence.index] for sentence in result["evidence"])


def test_one_missing_index_invalidates_whole_assessment(paper):
    client = Mock()
    client.responses.parse.return_value = reply("SUPPORT", [0, 1])
    with pytest.raises(ValueError) as error:
        assess_abstract("Claim", paper, client, MODEL)
    assert paper.doc_id in str(error.value) and "1" in str(error.value)


@pytest.mark.parametrize(
    ("status", "refused"),
    [("incomplete", False), ("completed", False), ("completed", True)],
)
def test_unavailable_assessment_has_no_verdict(paper, status, refused):
    client = Mock()
    output = (
        [SimpleNamespace(type="message", content=[SimpleNamespace(type="refusal")])]
        if refused
        else []
    )
    client.responses.parse.return_value = SimpleNamespace(
        status=status, output=output, output_parsed=None
    )
    with pytest.raises(ValueError, match="document A"):
        assess_abstract("Claim", paper, client, MODEL)


def test_claim_keeps_rank_and_metadata_after_middle_failure(abstracts):
    hits = [
        SearchHit(abstracts[doc_id], score)
        for doc_id, score in [
            ("1", 0.9),
            ("2", 0.6),
            ("9", 0.3),
        ]
    ]
    retriever, client = Mock(spec=Retriever), Mock()
    retriever.search.return_value = hits
    client.responses.parse.side_effect = [
        reply("SUPPORT", [0]),
        reply("SUPPORT", [19]),
        reply("NEI", []),
    ]

    result = verify_claim(
        "  Claim  ", retriever, client, MODEL, top_k=3, effort="low", use_examples=True
    )

    retriever.search.assert_called_once_with("Claim", top_k=3)
    assert result["claim"] == "Claim" and isinstance(result["results"], tuple)
    assert len(result["results"]) == len(hits)
    calls = client.responses.parse.call_args_list
    for rank, (hit, row, call) in enumerate(
        zip(hits, result["results"], calls, strict=True), 1
    ):
        assert (row["rank"], row["score"]) == (rank, hit.score)
        assert row["abstract"] is hit.abstract
        assert call.kwargs["input"] == _build_prompt("Claim", hit.abstract, True)
        assert call.kwargs["reasoning"] == {"effort": "low"}
    first, failed, last = result["results"]
    assert first["error"] is None and first["assessment"]["stance"] == "SUPPORT"
    assert first["assessment"]["evidence"] == hits[0].abstract.sentences
    assert failed["assessment"] is None and "19" in failed["error"]
    assert last["error"] is None and last["assessment"]["stance"] == "NEI"
    assert last["assessment"]["evidence"] == ()


@pytest.mark.parametrize(
    ("claim", "k"),
    [
        ("", 1),
        (" \t ", 1),
        ("Claim", True),
        ("Claim", 1.5),
        ("Claim", 2.0),
        ("Claim", "2"),
        ("Claim", 0),
        ("Claim", -1),
    ],
)
def test_bad_claim_input_never_searches(claim, k):
    retriever, client = Mock(spec=Retriever), Mock()
    with pytest.raises(ValueError):
        verify_claim(claim, retriever, client, MODEL, top_k=k)
    retriever.search.assert_not_called()
    client.responses.parse.assert_not_called()


def test_no_hits_and_retrieval_failure_make_no_model_calls():
    retriever, client = Mock(spec=Retriever), Mock()
    retriever.search.return_value = []
    assert verify_claim("Claim", retriever, client, MODEL) == {
        "claim": "Claim",
        "results": (),
    }
    retriever.search.assert_called_once_with("Claim", top_k=5)
    retriever.search.side_effect = RuntimeError("index unavailable")
    with pytest.raises(RuntimeError, match="index unavailable"):
        verify_claim("Claim", retriever, client, MODEL)
    client.responses.parse.assert_not_called()


def test_authentication_error_stops_after_first_hit(abstracts):
    retriever, client = Mock(spec=Retriever), Mock()
    retriever.search.return_value = [SearchHit(abstracts[k], 0.5) for k in ("1", "2")]
    request = httpx.Request("POST", "https://example.test/v1/responses")
    response = httpx.Response(401, request=request)
    client.responses.parse.side_effect = AuthenticationError(
        "unauthorized", response=response, body=None
    )
    with pytest.raises(AuthenticationError):
        verify_claim("Claim", retriever, client, MODEL)
    assert client.responses.parse.call_count == 1


@contextmanager
def live_client():
    from dotenv import dotenv_values

    key = dotenv_values(ROOT / ".env").get("OPENAI_API_KEY")
    if not key:
        pytest.fail(
            "Set OPENAI_API_KEY in the project .env to run the live checks.",
            pytrace=False,
        )
    try:
        with OpenAI(
            api_key=key,
            base_url="https://api.openai.com/v1",
            timeout=120,
            max_retries=0,
        ) as client:
            yield client
    except OpenAIError as exc:
        # Authentication error bodies can include portions of the submitted key.
        pytest.fail(
            f"Live OpenAI request failed: {type(exc).__name__} "
            f"(HTTP {getattr(exc, 'status_code', 'unknown')})",
            pytrace=False,
        )


@pytest.fixture(scope="module")
def scifact():
    from scifact_search.dataset import SciFactDataset

    return SciFactDataset(ROOT / "data/raw/scifact")


@pytest.mark.slow
@pytest.mark.parametrize(
    ("doc_id", "stance"), [("1649738", "SUPPORT"), ("14075252", "NEI")]
)
def test_live_scifact_control(scifact, doc_id, stance):
    claim = scifact.claims["train"]["1333"]
    paper = scifact.abstracts[doc_id]
    with live_client() as client:
        result = assess_abstract(claim.text, paper, client, MODEL)
    assert result["stance"] == stance, result["explanation"]
    assert result["explanation"].strip()
    if stance == "SUPPORT":
        assert 1 in {s.index for s in result["evidence"]}
        assert all(s in paper.sentences for s in result["evidence"])
    else:
        assert result["evidence"] == ()


@pytest.mark.slow
def test_live_hybrid_verifies_retrieved_scifact_papers(scifact):
    from scifact_search.retrieval.bm25 import open_bm25_retriever
    from scifact_search.retrieval.dense import open_dense_retriever
    from scifact_search.retrieval.hybrid import HybridRetriever

    collection = ROOT / "data/prepared/scifact/collection/corpus.jsonl"
    index_root = Path(os.environ.get("CS410_INDEX_ROOT", ROOT / "indexes")).expanduser()
    claim = scifact.claims["train"]["1333"].text
    with (
        open_bm25_retriever(
            collection, index_root / "bm25", scifact.abstracts, k1=1.5, b=0.5
        ) as lexical,
        open_dense_retriever(
            collection, index_root / "dense", scifact.abstracts, "bge-base"
        ) as dense,
        live_client() as client,
    ):
        hybrid = HybridRetriever(
            lexical, dense, method="cc", candidate_k=100, cc_alpha=0.75
        )
        result = verify_claim(claim, hybrid, client, MODEL, top_k=3)

    assert result["claim"] == claim
    rows = result["results"]
    assert [r["rank"] for r in rows] == [1, 2, 3]
    assert len({r["abstract"].doc_id for r in rows}) == len(rows)
    assert [r["score"] for r in rows] == sorted(
        (r["score"] for r in rows), reverse=True
    )
    cited = []
    for row in rows:
        paper = scifact.abstracts[row["abstract"].doc_id]
        assert row["abstract"] is paper
        assert row["error"] is None, (paper.doc_id, row["error"])
        assessment = row["assessment"]
        assert assessment is not None and assessment["explanation"].strip()
        assert bool(assessment["evidence"]) == (assessment["stance"] != "NEI")
        for sentence in assessment["evidence"]:
            assert sentence in paper.sentences
            cited.append((paper.doc_id, sentence.index))
    assert cited, "No retrieved paper yielded a citation for this smoke claim."
