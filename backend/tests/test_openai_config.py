"""OpenAI key storage, client setup, and usage records. No network calls."""

import logging

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import AuthenticationError, RateLimitError
from sqlalchemy import func, select

from app.main import app
from app.models import ApiUsage, Asset, Setting
from app.services import config_store, openai_api


KEY = "sk-test-fixture-key-not-real"


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def signed_in(client):
    assert client.post("/api/auth/login", json={"password": "test-password"}).status_code == 200
    return client


def test_api_key_is_encrypted_and_absent_from_responses(signed_in, db):
    response = signed_in.put("/api/config", json={"openai_api_key": KEY, "openai_model": "gpt-4o-mini"})
    assert response.status_code == 200
    body = response.text
    assert KEY not in body
    assert "openai_api_key" not in response.json()["settings"]
    assert response.json()["settings"]["openai_configured"] is True
    assert response.json()["settings"]["openai_model"] == "gpt-4o-mini"
    stored = db.get(Setting, "openai_api_key").value
    assert KEY not in stored
    assert config_store.get(db, "openai_api_key") == KEY

    signed_in.put("/api/config", json={"openai_api_key": ""})
    assert config_store.get(db, "openai_api_key") == KEY
    again = signed_in.get("/api/config")
    assert KEY not in again.text
    assert again.json()["settings"]["openai_configured"] is True


def test_missing_api_key_is_rejected_before_a_client_is_built(db):
    with pytest.raises(openai_api.OpenAIConfigError, match="not configured"):
        openai_api.client(db)
    config_store.put(db, "openai_api_key", "   ")
    db.commit()
    with pytest.raises(openai_api.OpenAIConfigError, match="not configured"):
        openai_api.api_key(db)


def test_client_uses_the_saved_key_and_does_not_log_it(db, caplog):
    config_store.put(db, "openai_api_key", KEY)
    db.commit()
    caplog.set_level(logging.DEBUG)
    built = openai_api.client(db)
    assert built.api_key == KEY
    assert built.max_retries == 0
    assert KEY not in caplog.text
    assert openai_api.model_name(db) == "gpt-4.1-mini"


def test_usage_row_keeps_the_asset_and_is_not_duplicated(db):
    asset = Asset(platform="meta", external_id="openai-usage", kind="image", source="upload")
    db.add(asset)
    db.flush()
    first = openai_api.record_usage(
        db, request_id="chatcmpl-test-1", status="succeeded", model="gpt-4.1-mini",
        asset_id=asset.id, input_tokens=1_000, output_tokens=500,
    )
    second = openai_api.record_usage(
        db, request_id="chatcmpl-test-1", status="succeeded", model="gpt-4.1-mini",
        asset_id=asset.id, input_tokens=9_000, output_tokens=9_000,
    )
    db.commit()
    assert first.id == second.id
    assert second.input_tokens == 1_000
    assert second.output_tokens == 500
    assert second.total_tokens == 1_500
    assert second.asset_id == asset.id
    assert second.provider == "openai"
    assert second.currency == "USD"
    assert second.status == "succeeded"
    assert second.requested_at is not None
    assert db.scalar(select(func.count()).select_from(ApiUsage)) == 1


def test_cost_uses_the_published_standard_rate(db):
    assert openai_api.estimate_cost("gpt-4.1-mini", 1_000, 500) == 0.0012
    assert openai_api.estimate_cost("gpt-4.1-mini", 1_000_000, 1_000_000) == 2.0
    assert openai_api.estimate_cost("unknown-model", 1_000, 500) is None
    row = openai_api.record_usage(
        db, request_id="chatcmpl-cost", status="succeeded", model="gpt-4.1-mini",
        input_tokens=1_000, output_tokens=500,
    )
    unpriced = openai_api.record_usage(
        db, request_id="chatcmpl-unpriced", status="succeeded", model="unknown-model",
        input_tokens=1_000, output_tokens=500,
    )
    assert row.estimated_cost == 0.0012
    assert unpriced.estimated_cost is None
    assert unpriced.currency == "USD"


def test_api_failure_is_recorded_without_the_key(db, caplog):
    config_store.put(db, "openai_api_key", KEY)
    db.commit()
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    response = httpx.Response(401, request=request, json={"error": {"message": KEY}})
    exc = AuthenticationError(f"Incorrect API key provided: {KEY}", response=response, body={"error": {"message": KEY}})
    message = openai_api.describe_failure(exc)
    assert message == "The OpenAI API key was rejected."
    assert KEY not in message
    caplog.set_level(logging.DEBUG)
    row = openai_api.record_usage(
        db, request_id="chatcmpl-rejected", status="failed", model=openai_api.model_name(db),
    )
    db.commit()
    assert row.status == "failed"
    assert row.input_tokens is None and row.estimated_cost is None
    assert KEY not in caplog.text
    plain = openai_api.describe_failure(RuntimeError(f"header Authorization Bearer {KEY}"))
    assert plain == "The OpenAI request failed."
    assert KEY not in plain


def sdk_rate_limit(code, kind, message, headers=None):
    """Build the exception the OpenAI SDK raises: body is the inner error object, not {"error": ...}."""
    inner = {"message": message, "type": kind, "param": None, "code": code}
    payload = {"error": inner}
    request = httpx.Request(
        "POST", "https://api.openai.com/v1/chat/completions", headers={"Authorization": f"Bearer {KEY}"},
    )
    response = httpx.Response(429, request=request, json=payload, headers={
        "Authorization": f"Bearer {KEY}", **(headers or {}),
    })
    return RateLimitError(f"Error code: 429 - {payload}", response=response, body=inner)


def test_sdk_rate_limit_keeps_safe_diagnostics_and_hides_secrets(caplog):
    org = "org-secretvalue"
    message = (
        f"Rate limit reached for gpt-4.1-mini in organization {org} on tokens per min (TPM): "
        f"Limit 200000, Used 200000, Requested 8000. Please try again in 2s. Key {KEY}."
    )
    exc = sdk_rate_limit("rate_limit_exceeded", "tokens", message, {
        "retry-after": "2",
        "x-ratelimit-limit-requests": "500",
        "x-ratelimit-remaining-requests": "499",
        "x-ratelimit-reset-requests": "120ms",
        "x-ratelimit-limit-tokens": "200000",
        "x-ratelimit-remaining-tokens": "0",
        "x-ratelimit-reset-tokens": "2s",
    })
    caplog.set_level(logging.DEBUG)
    text = openai_api.describe_failure(exc)
    assert text == (
        "OpenAI rate limit reached (tokens per minute). The request can be tried again later. "
        "Code: rate_limit_exceeded. Type: tokens. "
        "Rate limit reached for gpt-4.1-mini in organization [redacted] on tokens per min (TPM): "
        "Limit 200000, Used 200000, Requested 8000. Please try again in 2s. Key [redacted]. "
        "Retry-After: 2. "
        "x-ratelimit-limit-requests: 500. x-ratelimit-remaining-requests: 499. "
        "x-ratelimit-reset-requests: 120ms. x-ratelimit-limit-tokens: 200000. "
        "x-ratelimit-remaining-tokens: 0. x-ratelimit-reset-tokens: 2s."
    )
    assert KEY not in text and org not in text and "Bearer" not in text and "Authorization" not in text
    assert KEY not in caplog.text and org not in caplog.text and "Bearer" not in caplog.text
    assert "tokens per minute" in caplog.text and "Retry-After: 2" in caplog.text


def test_sdk_request_limit_is_labelled_separately_from_tokens():
    exc = sdk_rate_limit(
        "rate_limit_exceeded", "requests",
        "Rate limit reached for gpt-4.1-mini on requests per min (RPM): Limit 500, Used 500, Requested 1.",
        {"retry-after": "1"},
    )
    text = openai_api.describe_failure(exc)
    assert text.startswith("OpenAI rate limit reached (requests per minute).")
    assert "Code: rate_limit_exceeded." in text and "Type: requests." in text
    assert "requests per min (RPM)" in text and "Retry-After: 1." in text
    assert "tokens per minute" not in text


@pytest.mark.parametrize("code,lead", [
    ("insufficient_quota", "OpenAI quota is exhausted."),
    ("billing_hard_limit_reached", "An OpenAI spending limit blocked the request."),
    ("billing_not_active", "OpenAI billing is not active."),
])
def test_sdk_billing_errors_stay_separate_from_a_rate_limit(code, lead):
    exc = sdk_rate_limit(code, code, f"Billing check failed for {KEY}.", {"retry-after": "3600"})
    text = openai_api.describe_failure(exc)
    assert text.startswith(lead)
    assert f"Code: {code}." in text and f"Type: {code}." in text
    assert "Retry-After: 3600." in text
    assert "rate limit reached" not in text.lower()
    assert KEY not in text
