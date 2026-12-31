import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.app import app  # noqa: E402

client = TestClient(app)
PERSON = {"age": 42, "education": 13, "hours": 45, "job": "Exec-managerial", "employer": "Private", "family": "Married"}


def chance(**changes):
    reply = client.post("/api/predict", json=PERSON | changes)
    assert reply.status_code == 200, reply.text
    return reply.json()["chance"]


def test_pages():
    assert client.get("/").status_code == 200
    facts = client.get("/api/report").json()["facts"]
    assert facts["acc"] > facts["schooling_acc"] > facts["base_acc"]


def test_direction():
    assert chance() > 0.6 > 0.05 > chance(age=19, education=7, hours=20, job="Other-service", family="Never married")
    assert chance(education=9) < chance() < chance(education=16)
    assert chance(hours=15) < chance(hours=50)
    assert chance(gains=20000) > 0.9
    assert chance(family="Never married") < chance()


def test_bad_input():
    for wrong in ({"age": 3}, {"hours": 200}, {"job": "Wizard"}, {"education": 0}, {"gains": -5}):
        assert client.post("/api/predict", json=PERSON | wrong).status_code == 422
