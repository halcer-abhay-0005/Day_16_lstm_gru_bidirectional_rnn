"""API tests, with the 422 bodies asserted field by field.

The 422 is the deliverable of the FastAPI exercise, so the tests check
``loc``/``type`` rather than just the status code.  A future framework upgrade
that renames a validator error should fail here loudly.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from seq_gates.api import create_app

client = TestClient(create_app())


def test_health_is_independent_of_the_model():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_model_info_reports_the_served_checkpoint():
    r = client.get("/model/info")
    assert r.status_code == 200
    body = r.json()
    assert body["vocab_size"] > 2
    assert body["hidden"] > 0
    assert body["params"] > 0
    assert body["checkpoint"].startswith("lm_")


def test_ticket_path_parameter_roundtrip():
    r = client.get("/tickets/3")
    assert r.status_code == 200
    assert r.json()["id"] == 3


def test_unknown_ticket_is_404_not_422():
    r = client.get("/tickets/9999")
    assert r.status_code == 404
    assert "not found" in r.json()["detail"]


def test_bad_path_type_returns_422_with_loc_and_type():
    r = client.get("/tickets/abc")
    assert r.status_code == 422
    detail = r.json()["detail"]
    assert isinstance(detail, list) and detail
    assert detail[0]["loc"] == ["path", "ticket_id"]
    assert detail[0]["type"] == "int_parsing"
    assert detail[0]["input"] == "abc"


def test_query_parameters_filter_and_apply_defaults():
    r = client.get("/tickets", params={"priority": "High"})
    assert r.status_code == 200
    rows = r.json()
    assert rows and all(t["priority"] == "High" for t in rows)
    assert len(rows) <= 10  # default limit


def test_query_limit_is_enforced():
    r = client.get("/tickets", params={"limit": 2})
    assert r.status_code == 200
    assert len(r.json()) == 2


def test_limit_out_of_range_reports_greater_than_equal():
    r = client.get("/tickets", params={"limit": 0})
    assert r.status_code == 422
    err = r.json()["detail"][0]
    assert err["loc"] == ["query", "limit"]
    assert err["type"] == "greater_than_equal"
    assert err["ctx"]["ge"] == 1


def test_unknown_priority_enum_value_is_rejected():
    r = client.get("/tickets", params={"priority": "high"})
    assert r.status_code == 422
    err = r.json()["detail"][0]
    assert err["loc"] == ["query", "priority"]
    assert err["type"] == "enum"
    assert "High" in str(err["ctx"]["expected"])


def test_vocab_path_parameter_and_bounds():
    ok = client.get("/vocab/5")
    assert ok.status_code == 200
    assert ok.json()["token_id"] == 5
    assert len(ok.json()["char"]) == 1

    out_of_range = client.get("/vocab/999999")
    assert out_of_range.status_code == 422  # le=10000 fails before the handler

    bad_type = client.get("/vocab/seven")
    assert bad_type.status_code == 422
    assert bad_type.json()["detail"][0]["loc"] == ["path", "token_id"]


def test_generate_returns_prompt_plus_continuation():
    r = client.post("/generate", json={"prompt": "The Time ", "n_tokens": 20, "seed": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["text"].startswith("The Time ")
    assert len(body["text"]) >= len("The Time ") + 20


def test_temperature_out_of_bounds_is_422():
    r = client.post("/generate", json={"prompt": "The ", "temperature": 3.0})
    assert r.status_code == 422
    err = r.json()["detail"][0]
    assert err["loc"] == ["body", "temperature"]
    assert err["type"] == "less_than_equal"


def test_empty_prompt_is_422():
    r = client.post("/generate", json={"prompt": ""})
    assert r.status_code == 422
    assert r.json()["detail"][0]["type"] == "string_too_short"


def test_samples_query_validation_and_count():
    r = client.get("/samples", params={"limit": 2, "top_k": 8, "temperature": 0.7})
    assert r.status_code == 200
    rows = r.json()
    assert len(rows) == 2
    assert all(row["top_k"] == 8 for row in rows)

    too_many = client.get("/samples", params={"limit": 11})
    assert too_many.status_code == 422
    zero_top_k = client.get("/samples", params={"top_k": 0})
    assert zero_top_k.status_code == 422


def test_sampling_is_reproducible_for_a_seed():
    a = client.post("/generate", json={"prompt": "The ", "n_tokens": 30, "seed": 42, "temperature": 0.7})
    b = client.post("/generate", json={"prompt": "The ", "n_tokens": 30, "seed": 42, "temperature": 0.7})
    assert a.json()["text"] == b.json()["text"]


def test_invalid_json_body_is_422_not_500():
    r = client.post("/generate", content=b"{not json", headers={"content-type": "application/json"})
    assert r.status_code == 422
    assert r.json()["detail"][0]["type"] == "json_invalid"
