import logging

from fastapi.testclient import TestClient

from citerag.api.main import app

client = TestClient(app)


def test_response_carries_a_request_id():
    assert client.get("/health").headers["X-Request-ID"]


def test_incoming_request_id_is_echoed():
    response = client.get("/health", headers={"X-Request-ID": "abc123"})
    assert response.headers["X-Request-ID"] == "abc123"


def test_request_is_logged_with_status(caplog):
    with caplog.at_level(logging.INFO, logger="citerag.request"):
        client.get("/health")
    assert any("/health -> 200" in r.message for r in caplog.records)


def test_generated_request_ids_are_unique():
    ids = {client.get("/health").headers["X-Request-ID"] for _ in range(5)}
    assert len(ids) == 5


def test_unknown_route_is_logged_with_404(caplog):
    with caplog.at_level(logging.INFO, logger="citerag.request"):
        client.get("/does-not-exist")
    assert any("/does-not-exist -> 404" in r.message for r in caplog.records)
