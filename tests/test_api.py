from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("openai")

from fastapi.testclient import TestClient
from openai import OpenAIError

from scifact_search import api
from scifact_search.llm_fact_check import AbstractAssessment
from scifact_search.models import Abstract, SearchHit, Sentence

KEY = "sk-test-secret"
FIRST = Abstract(
    "11", "First study", (Sentence(0, "Background."), Sentence(1, "Drug X lowers Y.")), False
)
SECOND = Abstract("22", "Second study", (Sentence(0, "Unrelated."),), False)


def parsed(stance, indices):
    return SimpleNamespace(
        status="completed",
        output_parsed=AbstractAssessment(
            stance=stance, sentence_indices=indices, explanation="Because."
        ),
    )


@pytest.fixture
def setup(monkeypatch):
    retriever = Mock()
    retriever.search.return_value = [SearchHit(FIRST, 2.5), SearchHit(SECOND, 1.5)]
    openai_client = Mock()
    monkeypatch.setitem(api.state, "dataset", SimpleNamespace(abstracts={}))
    monkeypatch.setitem(api.state, "bm25", retriever)
    monkeypatch.setattr(api, "_openai_key", lambda: KEY)
    monkeypatch.setattr(api, "_openai_client", lambda key: openai_client)
    return SimpleNamespace(client=TestClient(api.app), retriever=retriever, openai=openai_client)


def test_verify_returns_assessments_in_rank_order(setup):
    setup.openai.responses.parse.side_effect = [
        parsed("SUPPORT", [1]),
        SimpleNamespace(status="incomplete", output_parsed=None),
    ]
    response = setup.client.post("/api/verify", json={"claim": "  Drug X lowers Y. ", "top_k": 2})
    assert response.status_code == 200
    body = response.json()
    setup.retriever.search.assert_called_once_with("Drug X lowers Y.", top_k=2)
    assert body["claim"] == "Drug X lowers Y."
    assert body["method"] == "bm25" and body["model"] == api.LLM_MODEL
    first, second = body["results"]
    assert first["rank"] == 1 and first["score"] == 2.5 and first["error"] is None
    assert first["abstract"]["doc_id"] == "11"
    assert first["abstract"]["sentences"][1] == {"index": 1, "text": "Drug X lowers Y."}
    assert first["assessment"] == {
        "stance": "SUPPORT",
        "explanation": "Because.",
        "evidence": [{"index": 1, "text": "Drug X lowers Y."}],
    }
    assert second["rank"] == 2 and second["assessment"] is None
    assert "incomplete" in second["error"]


def test_verify_without_key_does_not_search(setup, monkeypatch):
    monkeypatch.setattr(api, "_openai_key", lambda: None)
    response = setup.client.post("/api/verify", json={"claim": "Drug X lowers Y."})
    assert response.status_code == 503
    assert "OPENAI_API_KEY" in response.json()["detail"]
    setup.retriever.search.assert_not_called()


def test_openai_failure_is_reported_without_details(setup):
    setup.openai.responses.parse.side_effect = OpenAIError(f"bad key {KEY}")
    response = setup.client.post("/api/verify", json={"claim": "Drug X lowers Y."})
    assert response.status_code == 502
    assert response.json()["detail"] == "The OpenAI request failed: OpenAIError"
    assert not api.verify_lock.locked()


def test_retrieval_failure_releases_the_lock(setup):
    setup.retriever.search.side_effect = RuntimeError("index gone")
    response = setup.client.post("/api/verify", json={"claim": "Drug X lowers Y."})
    assert response.status_code == 503
    assert "RuntimeError" in response.json()["detail"]
    assert not api.verify_lock.locked()
    setup.openai.responses.parse.assert_not_called()


def test_only_one_fact_check_runs_at_a_time(setup):
    api.verify_lock.acquire()
    try:
        response = setup.client.post("/api/verify", json={"claim": "Drug X lowers Y."})
    finally:
        api.verify_lock.release()
    assert response.status_code == 429
    setup.retriever.search.assert_not_called()


@pytest.mark.parametrize(
    "payload",
    [
        {"claim": "   "},
        {"claim": ""},
        {"claim": "Drug X lowers Y.", "top_k": 6},
        {"claim": "Drug X lowers Y.", "method": "rerank"},
    ],
)
def test_invalid_requests_are_rejected(setup, payload):
    assert setup.client.post("/api/verify", json=payload).status_code == 422
    setup.retriever.search.assert_not_called()


def test_status_reports_fact_check(setup, monkeypatch):
    assert setup.client.get("/api/status").json()["fact_check"] == {
        "configured": True,
        "model": api.LLM_MODEL,
    }
    monkeypatch.setattr(api, "_openai_key", lambda: None)
    assert setup.client.get("/api/status").json()["fact_check"]["configured"] is False


def test_key_is_read_from_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(api, "PROJECT_ROOT", tmp_path)
    assert api._openai_key() is None
    (tmp_path / ".env").write_text(f"OPENAI_API_KEY={KEY}\n")
    assert api._openai_key() == KEY
    monkeypatch.setenv("OPENAI_API_KEY", "from-env")
    assert api._openai_key() == "from-env"


def test_llm_settings_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SCIFACT_LLM_MODEL", raising=False)
    monkeypatch.delenv("SCIFACT_LLM_EFFORT", raising=False)
    env_file = tmp_path / ".env"
    assert api._load_llm_settings(env_file) == ("gpt-6.1-terra", "low")

    env_file.write_text("SCIFACT_LLM_MODEL=file-model\nSCIFACT_LLM_EFFORT=medium\n")
    assert api._load_llm_settings(env_file) == ("file-model", "medium")

    monkeypatch.setenv("SCIFACT_LLM_MODEL", "shell-model")
    assert api._load_llm_settings(env_file) == ("shell-model", "medium")
    monkeypatch.setenv("SCIFACT_LLM_EFFORT", "high")
    assert api._load_llm_settings(env_file) == ("shell-model", "high")
