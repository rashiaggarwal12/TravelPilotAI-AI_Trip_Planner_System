"""The Streamlit page keeps the generated plan on screen across reruns
(every button click reruns the script), and sends the start date."""

import pytest
import requests
from streamlit.testing.v1 import AppTest

from tests.conftest import make_travel_response


class FakeResponse:
    def __init__(self, status_code, body):
        self.status_code = status_code
        self._body = body
        self.content = b"x"
        self.text = ""

    def json(self):
        return self._body


@pytest.fixture
def backend(monkeypatch):
    sent = {}
    plan = make_travel_response().model_dump(mode="json")
    trips = [{"id": "t1", "destination": "Goa, India", "start_date": "2026-12-13", "end_date": "2026-12-15",
              "plan_version": 1, "open_alerts": 0, "status": "active"}]
    run = {"trips_checked": 1, "alerts_created": [], "alerts_cleared": [], "errors": []}

    def fake_post(url, json=None, timeout=None, **kwargs):
        sent["query"] = json
        return FakeResponse(200, {"success": True, "data": plan, "trip_id": "t1", "verification": None})

    def fake_request(method, url, timeout=None, **kwargs):
        if url.endswith("/monitor/run"):
            return FakeResponse(200, run)
        if url.endswith("/trips"):
            return FakeResponse(200, trips)
        return FakeResponse(200, [])

    monkeypatch.setattr(requests, "post", fake_post)
    monkeypatch.setattr(requests, "request", fake_request)
    return sent


def test_plan_survives_a_monitor_button_click(backend):
    at = AppTest.from_file("../streamlit_app.py", default_timeout=30)
    at.run()
    at.text_input[0].input("Plan a 3 day trip to Goa")
    at.checkbox[0].check()
    next(b for b in at.button if "Generate" in b.label).click()
    at.run()
    assert not at.exception
    assert backend["query"]["monitor"] is True and backend["query"]["start_date"]
    assert any("itinerary has been generated" in s.value for s in at.success)

    next(b for b in at.button if "Run monitor now" in b.label).click()
    at.run()
    assert not at.exception
    assert any("itinerary has been generated" in s.value for s in at.success)
    assert any("Checked 1 trip(s)" in s.value for s in at.success)
