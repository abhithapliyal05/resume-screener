from fastapi.testclient import TestClient

from screener.api import app


def test_health_returns_ok():
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "llm_model" in body
    # The key must never be echoed back.
    assert "gemini_api_key" not in body
