from fastapi.testclient import TestClient

from eka import __version__
from eka.api.main import create_app
from eka.config import Settings


def test_healthz_reports_version_and_profile() -> None:
    client = TestClient(create_app(Settings(profile="lite")))
    response = client.get("/healthz")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["version"] == __version__
    assert body["profile"] == "lite"
    assert body["embedding_dim"] == 384
