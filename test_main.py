from fastapi.testclient import TestClient
from main import app

# Create a test client
client = TestClient(app)


def test_health_returns_200():
    response = client.get("/health")
    assert response.status_code == 200


def test_health_returns_ok_body():
    response = client.get("/health")
    assert response.json() == {"status": "ok"}


def test_health_returns_json():
    response = client.get("/health")
    assert "application/json" in response.headers["content-type"]


def test_health_rejects_post():
    response = client.post("/health")
    assert response.status_code == 405


def test_unknown_route_returns_404():
    response = client.get("/nope")
    assert response.status_code == 404