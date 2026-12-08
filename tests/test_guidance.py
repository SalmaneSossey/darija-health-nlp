from __future__ import annotations

import json
import os
from io import BytesIO
from urllib.error import HTTPError, URLError

import pytest
from fastapi.testclient import TestClient

from backend.app import rag
from backend.app.main import app


client = TestClient(app)
BOOKING_QUESTION = "kifach nakhod rdv f sbitar 3omomi?"


@pytest.mark.parametrize(
    ("question", "expected_id"),
    [
        (BOOKING_QUESTION, "mawiidi-book"),
        ("بغيت ناخد موعد فسبيطار عمومي", "mawiidi-book"),
        ("Comment réserver dans un hôpital public ?", "mawiidi-book"),
        ("Comment annuler mon RDV ?", "mawiidi-manage"),
        ("bghit n annuler lmaw3id", "mawiidi-manage"),
        ("كيفاش نلغي موعدي؟", "mawiidi-manage"),
        ("Comment trouver la liste des cliniques dans une province ?", "carte-sanitaire"),
        ("فين نلقى لائحة ديال السبيطارات فالإقليم؟", "carte-sanitaire"),
        ("chno howa portail si7ati?", "sehati-portal"),
        ("شنو الهدف ديال بوابة صحتي؟", "sehati-portal"),
        ("C’est quoi la couverture médicale AMO au Maroc ?", "amo-overview"),
        ("chkon kaykhlles l AMO tadamoun?", "amo-tadamon"),
        ("على شنو كيتحسب الاشتراك الشهري ديال أمو الشامل؟", "amo-achamil"),
        ("شنو الفرق بين أمو تضامن وأمو الشامل؟", "amo-plans"),
        ("Mon remboursement AMO a été refusé, à qui m’adresser ?", "amo-dispute"),
        ("فين نشكي إلى ترفض التعويض ديال الضمان الاجتماعي؟", "amo-dispute"),
        ("bghit nchki 3la service f sbitar", "chikaya-health"),
        ("فين نتبع الشكاية ديالي على المصحة؟", "chikaya-health"),
    ],
)
def test_extractive_returns_expected_top_passage(question, expected_id):
    response = client.post("/guidance", json={"question": question})
    assert response.status_code == 200
    result = response.json()
    top_source = result["retrieved"][0]
    assert result["status"] == "answered"
    assert result["source_ids"] == [expected_id]
    assert top_source["id"] == expected_id
    assert top_source["url"].startswith("https://")
    assert result["answer"] == top_source["passage"]


@pytest.mark.parametrize(
    "question",
    [
        "How do I replace a bicycle chain?",
        "3ndi wje3 f sedri w di9 f nefs",
        "Quelle dose de paracétamol prendre ?",
    ],
)
def test_no_retrieval_skips_the_generator(monkeypatch, question):
    def unexpected_generation(*args):
        pytest.fail("Generation should not run without retrieved evidence")

    monkeypatch.setattr(rag, "generate_answer", unexpected_generation)
    result = client.post(
        "/guidance", json={"question": question, "mode": "generative"}
    ).json()
    assert result["status"] == "insufficient_evidence"
    assert result["retrieved"] == result["source_ids"] == []


@pytest.mark.parametrize(
    ("generated", "expected_status"),
    [
        (
            {"answer": "T9der takhod rendez-vous f Mawiidi.", "source_ids": ["mawiidi-book"]},
            "answered",
        ),
        (
            {"answer": "An unsupported answer.", "source_ids": ["sehati-portal"]},
            "insufficient_evidence",
        ),
        ({"answer": "", "source_ids": []}, "insufficient_evidence"),
    ],
)
@pytest.mark.parametrize("provider", ["groq", "ollama"])
def test_generator_receives_evidence_and_citations_are_checked(
    monkeypatch, generated, expected_status, provider
):
    def fake_provider(request, *, timeout):
        payload = json.loads(request.data)
        context = json.loads(payload["messages"][1]["content"])
        assert payload["stream"] is False
        assert context == {
            "question": BOOKING_QUESTION,
            "passages": [
                source.model_dump(include={"id", "passage"})
                for source in rag.get_guidance_index().retrieve(BOOKING_QUESTION)
            ],
        }
        message = {"content": json.dumps(generated)}
        if provider == "groq":
            assert request.full_url == "https://api.groq.com/openai/v1/chat/completions"
            assert request.get_header("Authorization") == "Bearer test-key"
            assert request.get_header("User-agent") == "Darija-Health-NLP/0.1.0"
            assert request.get_header("Accept") == "application/json"
            assert payload["model"] == "openai/gpt-oss-20b"
            assert payload["reasoning_effort"] == "low"
            assert payload["include_reasoning"] is False
            assert payload["response_format"]["type"] == "json_schema"
            output = payload["response_format"]["json_schema"]
            assert output["strict"] is True
            assert output["schema"]["additionalProperties"] is False
            assert output["schema"]["required"] == ["answer", "source_ids"]
            envelope = {"choices": [{"message": message}]}
        else:
            assert request.full_url == "http://127.0.0.1:11434/api/chat"
            assert payload["model"] == "test-model"
            assert payload["format"]["required"] == ["answer", "source_ids"]
            envelope = {"message": message}
        return BytesIO(json.dumps(envelope).encode())

    if provider == "groq":
        monkeypatch.setenv("GROQ_API_KEY", "test-key")
    else:
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("RAG_OLLAMA_MODEL", "test-model")
    monkeypatch.delenv("RAG_OLLAMA_URL", raising=False)
    monkeypatch.setattr(rag, "urlopen", fake_provider)
    result = client.post(
        "/guidance", json={"question": BOOKING_QUESTION, "mode": "generative"}
    ).json()
    assert result["status"] == expected_status
    if expected_status == "answered":
        assert result["answer"] == generated["answer"]
        assert result["source_ids"] == generated["source_ids"]
    else:
        assert result["answer"] == rag.NO_EVIDENCE
        assert result["source_ids"] == []
        assert result["retrieved"]


def test_generator_failure_returns_service_unavailable(monkeypatch):
    def unavailable(*args, **kwargs):
        raise URLError("Connection refused")

    monkeypatch.setenv("RAG_OLLAMA_MODEL", "test-model")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(rag, "urlopen", unavailable)
    response = client.post(
        "/guidance", json={"question": BOOKING_QUESTION, "mode": "generative"}
    )
    assert response.status_code == 503


def test_generation_without_credentials_returns_configuration_error(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("RAG_OLLAMA_MODEL", raising=False)
    response = client.post("/guidance", json={"question": BOOKING_QUESTION, "mode": "generative"})
    assert response.status_code == 503
    assert "GROQ_API_KEY" in response.json()["detail"]


@pytest.mark.parametrize(
    ("status", "detail"), [(429, "rate limit"), (401, "credentials"), (403, "HTTP 403")]
)
def test_groq_error_returns_service_unavailable(monkeypatch, status, detail):
    def unavailable(request, *, timeout):
        raise HTTPError(request.full_url, status, "provider response", {}, None)

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(rag, "urlopen", unavailable)
    response = client.post("/guidance", json={"question": BOOKING_QUESTION, "mode": "generative"})
    assert response.status_code == 503
    assert detail in response.json()["detail"]
    assert "test-key" not in response.text


@pytest.mark.skipif(os.getenv("RUN_LIVE_GROQ_TEST") != "1", reason="Live Groq test is opt-in")
def test_live_groq_guidance():
    assert os.getenv("GROQ_API_KEY", "").strip(), "Set GROQ_API_KEY before running this test"
    response = client.post("/guidance", json={"question": BOOKING_QUESTION, "mode": "generative"})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["status"] == "answered"
    assert "mawiidi-book" in result["source_ids"]


def test_blank_questions_are_rejected():
    assert client.post("/guidance", json={"question": "  "}).status_code == 422
