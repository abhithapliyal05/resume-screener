"""Drives the Streamlit page against the real API, in process, with a fake model."""

from pathlib import Path

import pytest
import requests
from streamlit.testing.v1 import AppTest

from tests.test_api import JD, client, pdf  # noqa: F401  (client is a fixture)

APP = str(Path(__file__).resolve().parent.parent / "ui" / "app.py")


@pytest.fixture
def ui(client, monkeypatch):  # noqa: F811
    def request(method, url, timeout=None, **kwargs):
        response = client.request(method, url.removeprefix("http://127.0.0.1:8000"), **kwargs)
        response.ok = response.is_success
        return response

    monkeypatch.setattr(requests, "request", request)
    return AppTest.from_file(APP, default_timeout=30)


def test_job_to_ranking_and_evidence(ui, client):  # noqa: F811
    ui.run()
    ui.text_area[0].input(JD).run()
    ui.button[0].click().run()
    assert [h.value for h in ui.header] == ["1. Job description", "2. Requirements", "3. Resumes"]

    # AppTest cannot drive the file picker, so upload through the API as the page would.
    job = ui.session_state["job"]["job_id"]
    client.post(f"/jobs/{job}/resumes", files=[pdf("ravi.pdf", "Ravi Kumar\nPython developer")])
    ui.run()

    assert not ui.exception
    assert ui.header[-1].value == "5. Evidence"
    assert ui.dataframe[-1].value["Score"].tolist() == [75.0]
    shown = "\n".join(block.value for block in ui.code)
    assert "Python" in shown and "[NAME]" in shown and "Ravi" not in shown


def test_api_down_shows_a_message(monkeypatch):
    def refuse(*args, **kwargs):
        raise requests.ConnectionError

    monkeypatch.setattr(requests, "request", refuse)
    ui = AppTest.from_file(APP, default_timeout=30)
    ui.run()
    ui.text_area[0].input(JD).run()
    ui.button[0].click().run()
    assert "Cannot reach the API" in ui.error[0].value
