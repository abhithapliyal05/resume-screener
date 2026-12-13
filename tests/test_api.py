"""The API end to end, offline: fake LLM, word-count embedder, temporary database."""

import json

import pytest
from fastapi.testclient import TestClient

from screener.api import app, get_db, get_line_embedder, get_llm
from screener.db import Database
from screener.llm import FakeLLM
from tests.conftest import make_pdf
from tests.test_pipeline import WordEmbedder

JD = "We need an intern with Python experience. Docker is a bonus."


def fake_model(system, prompt, schema):
    if "<job_description>" in prompt:
        return json.dumps({"requirements": [{"text": "Python", "type": "must"}, {"text": "Docker", "type": "nice"}]})
    word = "Python" if "): Python" in prompt else "Docker"
    for row in prompt.split("<resume_lines>\n")[1].split("\n"):
        number, _, text = row.partition(": ")
        if word in text:
            return json.dumps({"verdict": "met", "line_ids": [int(number)], "quote": word})
    return json.dumps({"verdict": "missing", "line_ids": [], "quote": ""})


@pytest.fixture
def client(tmp_path):
    db = Database(str(tmp_path / "test.db"))
    llm = FakeLLM(fake_model)
    app.dependency_overrides = {get_db: lambda: db, get_llm: lambda: llm, get_line_embedder: WordEmbedder}
    yield TestClient(app)
    app.dependency_overrides = {}


def pdf(name, text):
    return ("files", (name, make_pdf(text), "application/pdf"))


def new_job(client):
    return client.post("/jobs", json={"description": JD}).json()["job_id"]


def test_upload_ranks_candidates_with_ties(client):
    job = new_job(client)
    files = [
        pdf("none.pdf", "Asha Rao\nSales experience"),
        pdf("both.pdf", "Ravi Kumar\nravi@example.com\nPython developer\nDocker deployments"),
        pdf("python-a.pdf", "Meera Nair\nPython scripts"),
        pdf("python-b.pdf", "John Paul\nPython tools"),
    ]
    results = client.post(f"/jobs/{job}/resumes", files=files).json()["results"]
    assert [r["score"] for r in results] == [0.0, 100.0, 75.0, 75.0]

    ranked = client.get(f"/jobs/{job}/ranking").json()["candidates"]
    assert [(c["filename"], c["rank"]) for c in ranked] == [
        ("both.pdf", 1), ("python-a.pdf", 2), ("python-b.pdf", 2), ("none.pdf", 4),
    ]


def test_evidence_shows_quotes_and_only_redacted_text(client):
    job = new_job(client)
    upload = client.post(f"/jobs/{job}/resumes", files=[pdf("r.pdf", "Ravi Kumar\nravi@example.com\nPython developer")])
    body = client.get(f"/candidates/{upload.json()['results'][0]['candidate_id']}/evidence").json()
    assert body["evidence"][0]["judgement"]["quote"] == "Python"
    assert body["evidence"][1]["judgement"]["verdict"] == "missing"
    stored = " ".join(ln["text"] for ln in body["lines"])
    assert "Ravi" not in stored and "example.com" not in stored


def test_one_bad_file_does_not_fail_the_batch(client):
    job = new_job(client)
    files = [("files", ("broken.pdf", b"not a pdf", "application/pdf")), pdf("ok.pdf", "Python developer")]
    results = client.post(f"/jobs/{job}/resumes", files=files).json()["results"]
    assert results[0]["error"] and results[0]["candidate_id"] is None
    assert results[1]["score"] == 75.0


def test_same_file_twice_is_not_counted_twice(client):
    job = new_job(client)
    same = pdf("r.pdf", "Python developer")
    client.post(f"/jobs/{job}/resumes", files=[same])
    again = client.post(f"/jobs/{job}/resumes", files=[same]).json()["results"][0]
    assert again["duplicate"] is True
    assert len(client.get(f"/jobs/{job}/ranking").json()["candidates"]) == 1


def test_requirements_can_be_edited_only_before_scoring(client):
    job = new_job(client)
    edited = {"requirements": [{"id": "R1", "text": "Python", "type": "nice"}]}
    assert client.put(f"/jobs/{job}/requirements", json=edited).status_code == 200
    result = client.post(f"/jobs/{job}/resumes", files=[pdf("r.pdf", "Python developer")]).json()
    assert result["results"][0]["score"] == 100.0
    assert client.put(f"/jobs/{job}/requirements", json=edited).status_code == 409


def test_duplicate_requirement_ids_are_rejected(client):
    job = new_job(client)
    item = {"id": "R1", "text": "Python", "type": "must"}
    assert client.put(f"/jobs/{job}/requirements", json={"requirements": [item, item]}).status_code == 422


@pytest.mark.parametrize("url", ["/jobs/999/ranking", "/candidates/999/evidence"])
def test_unknown_ids_are_404(client, url):
    assert client.get(url).status_code == 404
