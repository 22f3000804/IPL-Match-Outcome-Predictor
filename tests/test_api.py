import time

import pytest
from fastapi.testclient import TestClient

from api.main import app

MATCH = {
    "team1": "Mumbai Indians",
    "team2": "Chennai Super Kings",
    "venue": "Wankhede Stadium, Mumbai",
    "toss_winner": "Mumbai Indians",
    "toss_decision": "field",
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_and_options(client):
    assert client.get("/health").json() == {"status": "ok"}
    options = client.get("/options").json()
    assert len(options["teams"]) == 10
    assert "Wankhede Stadium" in options["venues"]


def test_predict_returns_probabilities_and_reasons(client):
    body = client.post("/predict", json=MATCH).json()
    assert body["team1_win_probability"] + body["team2_win_probability"] == pytest.approx(1, abs=1e-3)
    assert any(f["used_by_model"] for f in body["factors"])
    assert "betting" in body["disclaimer"]


def test_swapping_teams_gives_complementary_probability(client):
    swapped = {**MATCH, "team1": MATCH["team2"], "team2": MATCH["team1"]}
    p = client.post("/predict", json=MATCH).json()["team1_win_probability"]
    q = client.post("/predict", json=swapped).json()["team1_win_probability"]
    assert p + q == pytest.approx(1, abs=1e-3)


@pytest.mark.parametrize("change, status", [
    ({"team2": "Mumbai Indians"}, 400),
    ({"team1": "Rome Gladiators"}, 400),
    ({"toss_winner": "Delhi Capitals"}, 400),
    ({"toss_decision": "bowl"}, 422),
])
def test_bad_requests_are_rejected(client, change, status):
    assert client.post("/predict", json={**MATCH, **change}).status_code == status


def test_latency_under_200ms(client):
    times = []
    for _ in range(50):
        start = time.perf_counter()
        client.post("/predict", json=MATCH)
        times.append(time.perf_counter() - start)
    p95 = sorted(times)[int(0.95 * len(times))]
    assert p95 < 0.2, f"p95 latency {p95 * 1000:.0f} ms"
