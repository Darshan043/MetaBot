"""Groq key storage, client setup, and usage records. No network calls."""

import json
import logging
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    LengthFinishReasonError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
    UnprocessableEntityError,
)
from sqlalchemy import func, select

from app.main import app
from app.models import ApiUsage, Asset
from app.services import config_store, groq_api, openai_api, video_analysis


KEY = "gsk_testfixturekeynotreal"
OPENAI_KEY = "sk-openai-fixture-not-groq"


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def signed_in(client):
    assert client.post("/api/auth/login", json={"password": "test-password"}).status_code == 200
    return client


def test_groq_key_is_hidden_and_is_not_the_openai_key(signed_in, db):
    config_store.put(db, "openai_api_key", OPENAI_KEY)
    config_store.put(db, "groq_api_key", KEY)
    db.commit()
    response = signed_in.get("/api/config")
    assert response.status_code == 200
    settings = response.json()["settings"]
    assert KEY not in response.text and OPENAI_KEY not in response.text
    assert "groq_api_key" not in settings and "openai_api_key" not in settings
    assert settings["groq_configured"] is True
    assert settings["openai_configured"] is True
    assert settings["groq_model"] == "qwen/qwen3.8-27b"
    assert settings["openai_model"] == "gpt-4.1-mini"
    assert groq_api.api_key(db) == KEY
    assert groq_api.api_key(db) != openai_api.api_key(db)


def test_missing_groq_key_is_rejected_even_when_openai_is_configured(db):
    config_store.put(db, "openai_api_key", OPENAI_KEY)
    db.commit()
    with pytest.raises(groq_api.GroqConfigError, match="not configured"):
        groq_api.client(db)


def test_client_uses_the_groq_endpoint_and_does_not_retry_or_log_the_key(db, caplog):
    config_store.put(db, "groq_api_key", KEY)
    db.commit()
    caplog.set_level(logging.DEBUG)
    built = groq_api.client(db)
    assert built.api_key == KEY
    assert built.max_retries == 0
    assert "api.groq.com/openai/v1" in str(built.base_url)
    assert groq_api.model_name(db) == "qwen/qwen3.8-27b"
    assert KEY not in caplog.text


def test_completion_asks_for_strict_json_and_does_not_call_groq(db, monkeypatch):
    config_store.put(db, "groq_api_key", KEY)
    db.commit()
    seen = {}

    class FakeClient:
        def with_options(self, timeout):
            seen["timeout"] = timeout
            return self

        @property
        def chat(self):
            return self

        @property
        def completions(self):
            return self

        def create(self, **kwargs):
            seen["create"] = kwargs
            return "not-sent"

    monkeypatch.setattr(video_analysis.groq_api, "client", lambda _db: FakeClient())
    assert video_analysis._call(db, [{"role": "user", "content": "hi"}], None) == "not-sent"
    create = seen["create"]
    schema = create["response_format"]["json_schema"]
    assert seen["timeout"] == 120.0
    assert create["model"] == "qwen/qwen3.8-27b"
    assert create["response_format"]["type"] == "json_schema"
    assert schema["strict"] is True
    assert schema["schema"]["additionalProperties"] is False
    assert "summary" in schema["schema"]["required"]
    assert "recommendations" in schema["schema"]["required"]
    assert "on_screen_text" in schema["schema"]["required"]
    assert create["extra_body"] == {"reasoning_effort": "none", "reasoning_format": "hidden"}
    assert create["max_completion_tokens"] == 1500
    assert KEY not in str(create)


def test_call_sends_a_supplied_compact_schema(db, monkeypatch):
    config_store.put(db, "groq_api_key", KEY)
    db.commit()
    seen = {}

    class FakeClient:
        def with_options(self, timeout):
            return self

        @property
        def chat(self):
            return self

        @property
        def completions(self):
            return self

        def create(self, **kwargs):
            seen["create"] = kwargs
            return "not-sent"

    monkeypatch.setattr(video_analysis.groq_api, "client", lambda _db: FakeClient())
    compact = video_analysis.response_format(compact=True)
    assert video_analysis._call(
        db, [{"role": "user", "content": "hi"}], None, max_completion_tokens=900, schema=compact,
    ) == "not-sent"
    assert seen["create"]["response_format"] == compact
    assert seen["create"]["max_completion_tokens"] == 900
    assert seen["create"]["response_format"]["json_schema"]["strict"] is True


def test_schema_lists_every_report_field():
    required = video_analysis.response_format()["json_schema"]["schema"]["required"]
    assert set(required) == set(video_analysis.VideoReport.model_fields)


def test_groq_video_analysis_has_no_frame_or_multimodal_builder():
    assert not hasattr(video_analysis, "analysis_times")
    assert not hasattr(video_analysis, "build_messages")
    assert not hasattr(video_analysis, "review")


def test_usage_keeps_openai_rows_and_prices_only_the_known_groq_model(db):
    asset = Asset(platform="meta", external_id="groq-usage", kind="video", source="folder")
    db.add(asset)
    db.flush()
    openai_api.record_usage(
        db, request_id="chatcmpl-openai-kept", status="succeeded", model="gpt-4.1-mini",
        asset_id=asset.id, input_tokens=1_000, output_tokens=500,
    )
    groq_api.record_usage(
        db, request_id="groq-priced", status="succeeded", model="qwen/qwen3.8-27b",
        asset_id=asset.id, input_tokens=1_000, output_tokens=500,
    )
    unpriced = groq_api.record_usage(
        db, request_id="groq-unpriced", status="succeeded", model="some-other-model",
        asset_id=asset.id, input_tokens=1_000, output_tokens=500,
    )
    db.commit()
    assert db.scalar(select(func.count()).select_from(ApiUsage)) == 3
    kept = db.scalar(select(ApiUsage).where(ApiUsage.request_id == "chatcmpl-openai-kept"))
    priced = db.scalar(select(ApiUsage).where(ApiUsage.request_id == "groq-priced"))
    assert kept.provider == "openai" and kept.estimated_cost == 0.0012
    assert priced.provider == "groq" and priced.model == "qwen/qwen3.8-27b"
    assert priced.input_tokens == 1_000 and priced.output_tokens == 500
    assert priced.estimated_cost == 0.0028
    assert unpriced.provider == "groq" and unpriced.estimated_cost is None
    assert groq_api.estimate_cost("qwen/qwen3.8-27b", 1_000_000, 1_000_000) == 4.8


def test_groq_rate_limit_is_described_without_the_key(caplog):
    request = httpx.Request(
        "POST", "https://api.groq.com/openai/v1/chat/completions", headers={"Authorization": f"Bearer {KEY}"},
    )
    response = httpx.Response(429, request=request, headers={"retry-after": "2", "authorization": f"Bearer {KEY}"})
    exc = RateLimitError(
        f"Error code: 429 - {KEY}",
        response=response,
        body={"message": f"Limit reached for {KEY}.", "type": "tokens", "code": "rate_limit_exceeded"},
    )
    caplog.set_level(logging.DEBUG)
    text = groq_api.describe_failure(exc)
    assert text.startswith("Groq rate limit reached (tokens per minute).")
    assert "Code: rate_limit_exceeded." in text and "Retry-After: 2." in text
    assert "OpenAI" not in text
    assert KEY not in text and KEY not in caplog.text and "Bearer" not in text
    assert "status=429" in caplog.text and "provider=groq" in caplog.text
    assert groq_api.retry_delay(exc) == 2


def test_only_provider_rejected_rate_limits_are_retried():
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    quota = RateLimitError(
        "quota", response=httpx.Response(429, request=request),
        body={"error": {"code": "insufficient_quota", "message": "none"}},
    )
    invalid = BadRequestError(
        "bad", response=httpx.Response(400, request=request),
        body={"error": {"code": "json_validate_failed", "message": "no"}},
    )
    down = InternalServerError(
        "down", response=httpx.Response(500, request=request), body={"error": {"message": "later"}},
    )
    assert groq_api.retry_delay(quota) is None
    assert groq_api.retry_delay(invalid) is None
    assert groq_api.retry_delay(down) is None


def test_failed_json_names_a_missing_field_without_the_generation(caplog):
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    payload = {
        name: ([] if name in {"strengths", "weaknesses", "recommendations"} else "Insufficient evidence.")
        for name in groq_api._REPORT_FIELDS
    }
    payload["summary"] = "A short sentence."
    payload["speech_analysis"] = "UNIQUE_MISSING_BODY " + ("spoken words " * 20)
    del payload["weaknesses"]
    body = {
        "message": "Failed to generate JSON. Please adjust your prompt.",
        "type": "invalid_request_error",
        "code": "json_validate_failed",
        "failed_generation": json.dumps(payload),
    }
    exc = BadRequestError(
        "bad",
        response=httpx.Response(400, request=request, headers={"x-request-id": "req_missing_weaknesses"}),
        body={"error": body},
    )
    caplog.set_level(logging.DEBUG)
    text = groq_api.describe_failure(exc, model="qwen/qwen3.8-27b")
    assert "HTTP 400." in text and "Code: json_validate_failed." in text
    assert "Missing required field: weaknesses." in text
    assert "UNIQUE_MISSING_BODY" not in text and "UNIQUE_MISSING_BODY" not in caplog.text
    assert "generation_truncated=false" in caplog.text
    assert "missing_fields=weaknesses" in caplog.text
    assert "format=json_schema strict=true" in caplog.text
    assert "request_id=req_missing_weaknesses" in caplog.text
    assert "model=qwen/qwen3.8-27b" in caplog.text
    assert groq_api.retry_delay(exc) is None


def test_malformed_json_and_a_cut_off_object_are_not_a_report():
    with pytest.raises(video_analysis.ReportError):
        video_analysis.parse_report("{not json")
    with pytest.raises(video_analysis.ReportError):
        video_analysis.parse_report('{"summary": "cut')
    kept = video_analysis.parse_report(json.dumps({
        name: ([] if name in video_analysis._LIST_FIELDS else "Insufficient evidence.")
        for name in video_analysis.VideoReport.model_fields
    } | {"summary": "The opening states the offer."}))
    assert kept.summary == "The opening states the offer."


def test_truncated_required_word_is_not_a_field_named_miss():
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    full = (
        "Generated JSON does not match the expected schema. Please adjust your prompt. "
        "See 'failed_generation' for more details. Error: jsonschema: '' does not validate "
        "with /required: missing required property 'limitations'."
    )
    named = BadRequestError(
        "bad", response=httpx.Response(400, request=request),
        body={"error": {"code": "json_validate_failed", "message": full, "failed_generation": '{"summary": "cut'}},
    )
    text = groq_api.describe_failure(named)
    assert "Missing required field: limitations." in text
    assert "failed_generation" not in text
    assert "cut" not in text
    truncated = full[:180]
    assert truncated.endswith("miss")
    cut = BadRequestError(
        "bad", response=httpx.Response(400, request=request),
        body={"error": {"code": "json_validate_failed", "message": truncated}},
    )
    shown = groq_api.describe_failure(cut)
    assert "Missing required field: miss" not in shown
    assert "A required report field was omitted." in shown or "Generated JSON does not match" in shown
    assert "miss." not in shown


def groq_status(error_cls, status, body, request_id="req_groq_test_1"):
    """The SDK exception shape: body is the inner error object, and the raw text may contain the key."""
    request = httpx.Request(
        "POST", "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {KEY}"},
    )
    response = httpx.Response(status, request=request, json={"error": body}, headers={
        "x-request-id": request_id, "authorization": f"Bearer {KEY}",
    })
    return error_cls(f"Error code: {status} - {KEY}", response=response, body=body)


def test_http_errors_are_distinguished_and_secrets_stay_out_of_the_log(caplog):
    tail = "UNIQUE_TRANSCRIPT_TAIL"
    secret_message = (
        "response_format json_schema is not supported. "
        f"Authorization: Bearer {KEY}. " + ("spoken words " * 30) + tail
    )
    cases = [
        (groq_status(BadRequestError, 400, {
            "message": secret_message, "type": "invalid_request_error", "code": "unsupported_parameter",
        }), "Groq rejected the request. HTTP 400. Code: unsupported_parameter.", "status=400"),
        (groq_status(BadRequestError, 400, {
            "message": "Please reduce the length of the messages.",
            "type": "invalid_request_error", "code": "context_length_exceeded",
        }), "The Groq request is too large for the model. HTTP 400. Code: context_length_exceeded.", "status=400"),
        (groq_status(APIStatusError, 413, {
            "message": "Payload too large.", "type": "invalid_request_error", "code": "request_too_large",
        }), "The Groq request is too large for the model. HTTP 413.", "status=413"),
        (groq_status(AuthenticationError, 401, {"message": KEY, "code": "invalid_api_key"}),
         "The Groq API key was rejected.", "status=401"),
        (groq_status(PermissionDeniedError, 403, {"message": f"Model blocked for {KEY}", "code": "model_not_allowed"}),
         "The Groq API key is not allowed to use this model.", "status=403"),
        (groq_status(InternalServerError, 500, {"message": "internal failure", "code": "internal_error"}),
         "Groq had a server error. HTTP 500. Code: internal_error.", "status=500"),
        (groq_status(UnprocessableEntityError, 422, {
            "message": "Unknown parameter reasoning_effort.", "type": "invalid_request_error", "code": "unknown_parameter",
        }), "Groq rejected the request. HTTP 422. Code: unknown_parameter.", "status=422"),
        (groq_status(NotFoundError, 404, {"message": "model not found", "code": "model_not_found"}),
         "Groq could not find the requested model or endpoint. HTTP 404.", "status=404"),
        (APITimeoutError(httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")),
         "Groq did not respond in time.", "status=-"),
        (APIConnectionError(request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")),
         "Groq could not be reached.", "status=-"),
        (LengthFinishReasonError(completion=SimpleNamespace(usage=None)),
         "The Groq response hit the token limit before the report was complete.", "type=length_finish"),
    ]
    seen = set()
    caplog.set_level(logging.DEBUG)
    for exc, expected, marker in cases:
        caplog.clear()
        text = groq_api.describe_failure(exc, model="qwen/qwen3.8-27b")
        assert text.startswith(expected)
        assert text not in seen
        seen.add(text)
        assert KEY not in text and "Bearer" not in text and tail not in text
        assert "provider=groq" in caplog.text and "model=qwen/qwen3.8-27b" in caplog.text
        assert marker in caplog.text
        assert KEY not in caplog.text and "Bearer" not in caplog.text and tail not in caplog.text
        assert "Authorization" not in caplog.text
    hidden = groq_api.describe_failure(cases[0][0], model=KEY)
    assert hidden.startswith("Groq rejected the request.")
    assert KEY not in caplog.text and "model=-" in caplog.text
