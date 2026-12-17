"""Gemini client for video understanding. The key stays on the server.

The default model is the stable Gemini 3.6 Flash id documented at
https://ai.google.dev/gemini-api/docs/models/gemini-3.6-flash
(inputs include video; structured output is supported). gemini-3.5-flash is
deprecated and is not used.

Paid standard token rates on that page, USD per 1,000,000 tokens:
input $0.75 and output $3.75 through 31 December 2026;
input $1.50 and output $7.50 from 1 January 2027.
Output includes thinking tokens. Any other model is stored with no cost.
The client does not retry.
"""

import json
import re
from datetime import date, datetime, timezone
from decimal import Decimal, ROUND_HALF_UP

import httpx
from google import genai
from google.genai import _interactions_errors as interaction_errors
from google.genai import errors, types
from sqlalchemy.orm import Session

from . import config_store, openai_api

PROVIDER = "gemini"
_DIAGNOSTIC_BODY_LIMIT = 8000
_DIAGNOSTIC_STRING_LIMIT = 2000
_SENSITIVE_FIELDS = frozenset({
    "accesskey", "accesstoken", "apikey", "authorization", "clientsecret",
    "bearertoken", "cookie", "credential", "credentials", "idtoken", "key",
    "oauthtoken", "password", "refreshtoken", "privatekey", "secret", "secretkey",
    "sessionid", "setcookie", "signature", "signedurl", "token", "xapikey",
    "xgoogapikey",
})
_SECRET_VALUE = re.compile(
    r"(?i)AIza[A-Za-z0-9_-]{20,}|ya29\.[A-Za-z0-9._-]{20,}|EA[A-Z0-9]{20,}|"
    r"gsk_[A-Za-z0-9_-]{8,}|sk-[A-Za-z0-9_-]{8,}|"
    r"[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}|"
    r"(?:authorization|proxy-authorization)\s*[:=]\s*(?:(?:bearer|basic)\s+)?[^\s,;\"']+|"
    r"Bearer\s+[^\s,;\"']+|(?:api[_-]?key|key|access[_-]?token|refresh[_-]?token|"
    r"client[_-]?secret|password)\s*[:=]\s*[^\s,;\"']+"
)
# Verified stable id. Video is a supported input.
DEFAULT_MODEL = "gemini-3.6-flash"
PRICED_MODEL = DEFAULT_MODEL
_RATE_CHANGE = date(2027, 1, 1)
_RATES_UNTIL_2027 = (Decimal("0.75"), Decimal("3.75"))
_RATES_FROM_2027 = (Decimal("1.50"), Decimal("7.50"))
_COST_PLACES = Decimal("0.000001")
# One request deadline. HttpOptions.timeout is milliseconds. Attempts stay at 1.
REQUEST_TIMEOUT_MS = 180_000


class GeminiConfigError(RuntimeError):
    pass


def pricing_day() -> date:
    return date.today()


def api_key(db: Session) -> str:
    """Return the Gemini key. Other provider keys are never used, and this key is not logged."""
    key = str(config_store.get(db, "gemini_api_key") or "").strip()
    if not key:
        raise GeminiConfigError("A Gemini API key is not configured.")
    return key


def model_name(db: Session) -> str:
    name = str(config_store.get(db, "gemini_model") or "").strip()
    if not name:
        raise GeminiConfigError("A Gemini model is not configured.")
    return name


def client(db: Session) -> genai.Client:
    """A Gemini Developer client. Retries are off, so one call is one attempt."""
    options = types.HttpOptions(
        timeout=REQUEST_TIMEOUT_MS,
        retry_options=types.HttpRetryOptions(attempts=1),
    )
    return genai.Client(api_key=api_key(db), http_options=options)


def estimate_cost(model: str, input_tokens: int, output_tokens: int, *, on: date | None = None) -> float | None:
    """Estimated USD cost, or None when this model has no verified Gemini rate."""
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts cannot be negative.")
    if model != PRICED_MODEL:
        return None
    incoming, outgoing = _RATES_UNTIL_2027 if (on or pricing_day()) < _RATE_CHANGE else _RATES_FROM_2027
    cost = (Decimal(input_tokens) * incoming + Decimal(output_tokens) * outgoing) / Decimal(1_000_000)
    return float(cost.quantize(_COST_PLACES, rounding=ROUND_HALF_UP))


def _detail_text(exc: BaseException) -> str:
    """Status and message used only to classify an error. The result is not stored or logged."""
    parts = [str(getattr(exc, "status", "") or "")]
    message = getattr(exc, "message", None)
    if isinstance(message, str):
        parts.append(message)
    return " ".join(parts).casefold()


def is_missing_file(exc: BaseException) -> bool:
    return getattr(exc, "code", None) == 404 or getattr(exc, "status", None) == "NOT_FOUND"


def status_code_of(exc: BaseException) -> int | None:
    """HTTP status from either SDK family or an HTTP response exception."""
    for name in ("status_code", "code"):
        value = getattr(exc, name, None)
        if isinstance(value, int):
            return value
    response = getattr(exc, "response", None)
    value = getattr(response, "status_code", None)
    if isinstance(value, int):
        return value
    return None


def error_diagnostic(
    exc: BaseException,
    *,
    operation: str,
    request_stage: str,
    asset_id: int,
    attempt: int,
    request_may_have_been_accepted: bool,
    manual_investigation_required: bool,
    timestamp: datetime | None = None,
) -> dict:
    """Build bounded, redacted provider diagnostics without reading request headers."""
    try:
        body = _provider_error_body(exc)
        error = _provider_error_object(body)
        message = error.get("message") or (body.get("message") if isinstance(body, dict) else None)
        if not isinstance(message, str):
            message = getattr(exc, "message", None)
        code = (
            error.get("status") or error.get("code")
            or (body.get("status") or body.get("code") if isinstance(body, dict) else None)
        )
        details = error.get("details")
        safe_body = _bounded_provider_value(body)
        safe_message = _safe_provider_text(message)
        safe_code = _safe_provider_text(str(code), limit=200) if code is not None else None
        safe_details = _bounded_provider_value(details)
    except Exception:
        safe_body = {"diagnostic_extraction_failed": True}
        safe_message = ""
        safe_code = None
        safe_details = None
    try:
        http_status = status_code_of(exc)
    except Exception:
        http_status = None
    moment = timestamp or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return {
        "provider": PROVIDER,
        "operation": operation,
        "http_status": http_status,
        "provider_error_code": safe_code,
        "provider_message": safe_message,
        "provider_details": safe_details,
        "provider_body": safe_body,
        "exception_class": type(exc).__name__,
        "request_stage": request_stage,
        "asset_id": int(asset_id),
        "attempt": max(int(attempt), 1),
        "timestamp": moment.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "request_may_have_been_accepted": bool(request_may_have_been_accepted),
        "manual_investigation_required": bool(manual_investigation_required),
    }


def _provider_error_body(exc: BaseException):
    for attribute in ("body", "details"):
        try:
            body = getattr(exc, attribute, None)
        except Exception:
            continue
        if body is not None:
            if isinstance(body, (str, bytes)):
                if len(body) > _DIAGNOSTIC_BODY_LIMIT:
                    return {"truncated": True, "body_omitted": True}
                try:
                    return json.loads(body)
                except Exception:
                    return body.decode("utf-8", errors="replace") if isinstance(body, bytes) else body
            return body
    try:
        response = getattr(exc, "response", None)
    except Exception:
        return None
    try:
        content = getattr(response, "content", None)
    except Exception:
        content = None
    if isinstance(content, (str, bytes)) and len(content) > _DIAGNOSTIC_BODY_LIMIT:
        return {"truncated": True, "body_omitted": True}
    try:
        read_json = getattr(response, "json", None)
    except Exception:
        return None
    if callable(read_json):
        try:
            return read_json()
        except Exception:
            return None
    return None


def _provider_error_object(body) -> dict:
    if not isinstance(body, dict):
        return {}
    nested = body.get("error")
    return nested if isinstance(nested, dict) else body


def _safe_provider_text(value, *, limit: int = _DIAGNOSTIC_STRING_LIMIT) -> str:
    if not isinstance(value, str):
        return ""
    if len(value) > limit * 2:
        return "[TRUNCATED]"
    cleaned = " ".join(_SECRET_VALUE.sub("[REDACTED]", value).split())
    return cleaned[:limit]


def _bounded_provider_value(value):
    safe = _safe_provider_value(value)
    encoded = json.dumps(safe, ensure_ascii=True)
    if len(encoded) > _DIAGNOSTIC_BODY_LIMIT:
        return {"truncated": True, "body_omitted": True}
    return safe


def _safe_provider_value(value, *, depth: int = 0, budget: list[int] | None = None):
    if budget is None:
        budget = [200]
    if budget[0] <= 0:
        return "[TRUNCATED]"
    budget[0] -= 1
    if depth > 8:
        return "[TRUNCATED]"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return _safe_provider_text(value)
    if isinstance(value, dict):
        safe = {}
        for index, (key, item) in enumerate(value.items()):
            if index >= 40 or budget[0] <= 0:
                break
            name = _safe_provider_text(str(key), limit=100)
            normalized = re.sub(r"[^a-z]", "", name.casefold())
            safe[name] = (
                "[REDACTED]" if normalized in _SENSITIVE_FIELDS
                else _safe_provider_value(item, depth=depth + 1, budget=budget)
            )
        return safe
    if isinstance(value, (list, tuple)):
        safe = []
        for item in value[:40]:
            if budget[0] <= 0:
                break
            safe.append(_safe_provider_value(item, depth=depth + 1, budget=budget))
        return safe
    return "[UNSUPPORTED_PROVIDER_DETAIL]"


def is_timeout(exc: BaseException) -> bool:
    status = getattr(exc, "status", None)
    code = getattr(exc, "code", None)
    return (
        isinstance(exc, (TimeoutError, httpx.TimeoutException, interaction_errors.APITimeoutError))
        or status == "DEADLINE_EXCEEDED"
        or code in (408, 504)
    )


def is_network(exc: BaseException) -> bool:
    if isinstance(exc, interaction_errors.APITimeoutError):
        return False
    return isinstance(exc, (ConnectionError, httpx.TransportError, interaction_errors.APIConnectionError)) and not is_timeout(exc)


def is_retryable(exc: BaseException) -> bool:
    """A later tick may repeat a Files API timeout, network failure, or server error.

    Interactions failures stay failed. Their status_code is not a signal to submit again.
    """
    if isinstance(exc, (GeminiConfigError, interaction_errors.GeminiNextGenAPIClientError)):
        return False
    if is_timeout(exc) or is_network(exc):
        return True
    code = getattr(exc, "code", None)
    return isinstance(exc, errors.ServerError) or code in (500, 502, 503, 529)


def describe_failure(exc: BaseException) -> str:
    """A Gemini message safe to store. Exception text, keys, and request headers are left out."""
    if isinstance(exc, GeminiConfigError):
        return str(exc)
    status = getattr(exc, "status", None)
    code = status_code_of(exc)
    detail = _detail_text(exc)
    if (
        code in (401, 403)
        or status in {"UNAUTHENTICATED", "PERMISSION_DENIED", "API_KEY_INVALID"}
        or isinstance(exc, (interaction_errors.AuthenticationError, interaction_errors.PermissionDeniedError))
        or "api key" in detail
    ):
        return "The Gemini API key was rejected."
    if code == 429 or status == "RESOURCE_EXHAUSTED" or isinstance(exc, interaction_errors.RateLimitError):
        if "quota" in detail:
            return "Gemini quota is exhausted."
        return "Gemini rate limit reached. The request can be tried again later."
    if is_timeout(exc):
        return "Gemini did not respond in time."
    if is_network(exc):
        return "Gemini could not be reached."
    if isinstance(exc, (errors.APIError, interaction_errors.APIError)):
        return "Gemini returned an error."
    return "The Gemini request failed."


def record_usage(db: Session, **kwargs):
    """Store one Gemini call. Cost is filled only for the verified model rate."""
    kwargs["provider"] = PROVIDER
    input_tokens, output_tokens = kwargs.get("input_tokens"), kwargs.get("output_tokens")
    if kwargs.get("estimated_cost") is None and input_tokens is not None and output_tokens is not None:
        kwargs["estimated_cost"] = estimate_cost(str(kwargs.get("model") or ""), input_tokens, output_tokens)
    return openai_api.record_usage(db, **kwargs)
