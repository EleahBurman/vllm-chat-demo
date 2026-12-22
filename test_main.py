
import httpx
from fastapi.testclient import TestClient
from main import app, MODEL_NAME

# Create a test client
client = TestClient(app)



# -------------------------
# Health tests
# -------------------------

def test_health_returns_200(monkeypatch):
    async def fake_get(self, url):
        return httpx.Response(
            200,
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)

    response = client.get("/health")
    assert response.status_code == 200


def test_health_returns_ok_body(monkeypatch):
    async def fake_get(self, url):
        return httpx.Response(
            200,
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)

    response = client.get("/health")
    assert response.json()["status"] == "ok"


def test_health_returns_json(monkeypatch):
    async def fake_get(self, url):
        return httpx.Response(
            200,
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)

    response = client.get("/health")
    assert "application/json" in response.headers["content-type"]


def test_health_rejects_post():
    response = client.post("/health")
    assert response.status_code == 405


def test_unknown_route_returns_404():
    response = client.get("/nope")
    assert response.status_code == 404


# -------------------------
# Model health tests
# -------------------------

def test_health_model_online(monkeypatch):
    async def fake_get(self, url):
        return httpx.Response(
            200,
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["model_online"] is True
    assert response.json()["model"] == MODEL_NAME


def test_health_model_server_error(monkeypatch):
    async def fake_get(self, url):
        return httpx.Response(
            500,
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["model_online"] is False


def test_health_model_server_down(monkeypatch):
    async def fake_get(self, url):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["model_online"] is False



# -------------------------
# Chat success test
# -------------------------

def test_chat_returns_reply(monkeypatch):
    async def fake_post(self, url, json):
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Hi there"}}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

    response = client.post("/chat", json={"message": "Hello"})
    assert response.status_code == 200
    assert response.json() == {"reply": "Hi there"}


# -------------------------
# Error handling tests
# -------------------------

def test_chat_model_server_down(monkeypatch):
    async def fake_post(self, url, json):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

    response = client.post("/chat", json={"message": "Hello"})
    assert response.status_code == 503


def test_chat_model_server_error(monkeypatch):
    async def fake_post(self, url, json):
        return httpx.Response(
            500,
            json={"error": "Internal server error"},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

    response = client.post("/chat", json={"message": "Hello"})
    assert response.status_code == 502


def test_chat_empty_choices(monkeypatch):
    async def fake_post(self, url, json):
        return httpx.Response(
            200,
            json={"choices": []},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

    response = client.post("/chat", json={"message": "Hello"})
    assert response.status_code == 502


def test_chat_missing_fields(monkeypatch):
    async def fake_post(self, url, json):
        return httpx.Response(
            200,
            json={},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

    response = client.post("/chat", json={"message": "Hello"})
    assert response.status_code == 502


# -------------------------
# Payload check
# -------------------------

def test_chat_sends_correct_payload(monkeypatch):
    captured_payload = []

    async def fake_post(self, url, json):
        captured_payload.append(json)

        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Hello back"}}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

    response = client.post("/chat", json={"message": "Testing payload"})

    assert response.status_code == 200
    assert captured_payload[0]["model"] == MODEL_NAME
    assert captured_payload[0]["messages"][1]["content"] == "Testing payload"
    assert captured_payload[0]["messages"][0]["role"] == "system"

# -------------------------
# Input validation tests
# -------------------------

def test_chat_empty_message():
    response = client.post("/chat", json={"message": ""})
    assert response.status_code == 422


def test_chat_missing_message():
    response = client.post("/chat", json={})
    assert response.status_code == 422


def test_chat_wrong_message_type():
    response = client.post("/chat", json={"message": 123})
    assert response.status_code == 422


def test_chat_no_body():
    response = client.post("/chat")
    assert response.status_code == 422


def test_chat_message_too_long():
    response = client.post("/chat", json={"message": "a" * 4001})
    assert response.status_code == 422


# -------------------------
# Boundary tests
# -------------------------

def test_chat_one_character(monkeypatch):
    async def fake_post(self, url, json):
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "OK"}}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

    response = client.post("/chat", json={"message": "a"})
    assert response.status_code == 200


def test_chat_exactly_4000_characters(monkeypatch):
    async def fake_post(self, url, json):
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "OK"}}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

    response = client.post("/chat", json={"message": "a" * 4000})
    assert response.status_code == 200
