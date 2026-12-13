from fastapi.testclient import TestClient

from citerag.api import deps
from citerag.api.deps import get_pipeline
from citerag.api.main import app
from citerag.core.config import Settings
from tests.integration.test_ask import FakePipeline


def teardown_function():
    app.dependency_overrides.clear()


def use_key(monkeypatch, key):
    monkeypatch.setattr(deps, "get_settings", lambda: Settings(_env_file=None, api_key=key))
    app.dependency_overrides[get_pipeline] = lambda: FakePipeline()
    return TestClient(app)


def test_requests_without_key_are_rejected_when_key_is_set(monkeypatch):
    client = use_key(monkeypatch, "secret")
    assert client.post("/v1/ask", json={"question": "valid question"}).status_code == 401
    assert client.get("/v1/documents").status_code == 401


def test_wrong_key_is_rejected_and_right_key_accepted(monkeypatch):
    client = use_key(monkeypatch, "secret")
    body = {"question": "valid question"}
    assert client.post("/v1/ask", json=body, headers={"X-API-Key": "nope"}).status_code == 401
    assert client.post("/v1/ask", json=body, headers={"X-API-Key": "secret"}).status_code == 200


def test_auth_is_off_when_no_key_configured(monkeypatch):
    client = use_key(monkeypatch, "")
    assert client.post("/v1/ask", json={"question": "valid question"}).status_code == 200


def test_health_stays_public(monkeypatch):
    assert use_key(monkeypatch, "secret").get("/health").status_code == 200


def test_empty_key_header_is_rejected_when_key_is_set(monkeypatch):
    client = use_key(monkeypatch, "secret")
    response = client.post("/v1/ask", json={"question": "valid question"}, headers={"X-API-Key": ""})
    assert response.status_code == 401


def test_documents_delete_requires_key(monkeypatch):
    assert use_key(monkeypatch, "secret").delete("/v1/documents/a.txt").status_code == 401


def test_rejected_requests_still_carry_a_request_id(monkeypatch):
    client = use_key(monkeypatch, "secret")
    response = client.post("/v1/ask", json={"question": "valid question"})
    assert response.status_code == 401
    assert response.headers["X-Request-ID"]
