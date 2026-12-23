import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


@pytest.mark.parametrize("text,label", [
    ("A wonderful film with excellent performances. I loved it.", "positive"),
    ("Terrible plot, awful acting and a complete waste of time.", "negative"),
])
def test_predict(client, text, label):
    body = client.post("/predict", json={"text": text}).json()
    assert body["label"] == label
    assert 0.5 <= body["confidence"] <= 1


@pytest.mark.parametrize("payload", [{}, {"text": ""}, {"text": "<br />"}])
def test_bad_input(client, payload):
    assert client.post("/predict", json=payload).status_code == 422
