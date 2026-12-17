"""OpenAI client setup and usage records. The key stays on the server.

Standard prices are USD per 1,000,000 tokens, from OpenAI's published price list.
Cached, batch, and priority rates are not applied: input tokens are priced at the
standard input rate. A model that is not listed is still recorded, with no cost.
"""

import logging
import re
from decimal import Decimal, ROUND_HALF_UP

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    OpenAI,
    PermissionDeniedError,
    RateLimitError,
)
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..models import ApiUsage
from . import config_store

log = logging.getLogger(__name__)

PROVIDER = "openai"
# Published standard rates: (input, output) USD per 1,000,000 tokens.
STANDARD_RATES_USD_PER_MILLION: dict[str, tuple[str, str]] = {
    "gpt-4.1": ("2.00", "8.00"),
    "gpt-4.1-mini": ("0.40", "1.60"),
    "gpt-4o": ("2.50", "10.00"),
    "gpt-4o-mini": ("0.15", "0.60"),
    "gpt-5.4-mini": ("0.75", "4.50"),
}
_COST_PLACES = Decimal("0.000001")


class OpenAIConfigError(RuntimeError):
    pass


def api_key(db: Session) -> str:
    """Return the saved key, or raise when none is configured. The key is not logged."""
    key = str(config_store.get(db, "openai_api_key") or "").strip()
    if not key:
        raise OpenAIConfigError("An OpenAI API key is not configured.")
    return key


def model_name(db: Session) -> str:
    name = str(config_store.get(db, "openai_model") or "").strip()
    if not name:
        raise OpenAIConfigError("An OpenAI model is not configured.")
    return name


def client(db: Session) -> OpenAI:
    """Build a client. Retries stay with the caller so one request makes one usage row."""
    return OpenAI(api_key=api_key(db), max_retries=0, timeout=60.0)


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Estimated standard-tier cost in USD, or None when this model has no listed rate."""
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts cannot be negative.")
    rates = STANDARD_RATES_USD_PER_MILLION.get(model)
    if rates is None:
        return None
    cost = (Decimal(input_tokens) * Decimal(rates[0]) + Decimal(output_tokens) * Decimal(rates[1])) / Decimal(1_000_000)
    return float(cost.quantize(_COST_PLACES, rounding=ROUND_HALF_UP))


_QUOTA_CODES = frozenset({"insufficient_quota", "billing_hard_limit_reached", "billing_not_active"})
# The SDK stores the inner error object on the exception. A wrapped {"error": {...}} body is accepted too.
_ERROR_FIELDS = ("message", "type", "code")
_TOKEN = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
_SECRET_TEXT = re.compile(
    r"(?i)sk-[A-Za-z0-9_-]{8,}|gsk_[A-Za-z0-9]{8,}|bearer\s+\S+|authorization\s*[:=]\s*\S+|api[_-]?key\s*[:=]\s*\S+"
    r"|org-[A-Za-z0-9]+|proj_[A-Za-z0-9]+"
)
_HEADER_VALUE = re.compile(r"^[A-Za-z0-9 .,:+_-]{1,80}$")
# Only these response headers are diagnostic. Authorization and other request headers are never read.
_RATE_HEADERS = (
    ("retry-after", "Retry-After"),
    ("x-ratelimit-limit-requests", "x-ratelimit-limit-requests"),
    ("x-ratelimit-remaining-requests", "x-ratelimit-remaining-requests"),
    ("x-ratelimit-reset-requests", "x-ratelimit-reset-requests"),
    ("x-ratelimit-limit-tokens", "x-ratelimit-limit-tokens"),
    ("x-ratelimit-remaining-tokens", "x-ratelimit-remaining-tokens"),
    ("x-ratelimit-reset-tokens", "x-ratelimit-reset-tokens"),
)


def _text(value) -> str:
    return value.strip() if isinstance(value, str) else ""


def _token(value) -> str:
    text = _text(value)
    return text if _TOKEN.fullmatch(text) else ""


def _safe_text(value: str, limit: int = 400) -> str:
    """Drop keys, bearer tokens, and account identifiers. The raw exception text is not used."""
    cleaned = " ".join(_SECRET_TEXT.sub("[redacted]", value).split())
    if not cleaned.replace("[redacted]", "").strip(" .,"):
        return ""
    return cleaned[:limit]


def _error_object(exc: BaseException) -> dict:
    """Return the inner error object the OpenAI SDK attaches to exc.body."""
    body = getattr(exc, "body", None)
    if not isinstance(body, dict):
        return {}
    nested = body.get("error")
    if isinstance(nested, dict) and any(name in nested for name in _ERROR_FIELDS):
        return nested
    if any(name in body for name in _ERROR_FIELDS):
        return body
    return {}


def _error_fields(exc: BaseException) -> tuple[str, str, str]:
    error = _error_object(exc)
    kind = _token(error.get("type")) or _token(getattr(exc, "type", None))
    code = _token(error.get("code")) or _token(getattr(exc, "code", None))
    return kind, code, _safe_text(_text(error.get("message")))


def _rate_headers(exc: BaseException) -> list[tuple[str, str]]:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return []
    found = []
    for name, label in _RATE_HEADERS:
        value = _safe_text(_text(headers.get(name)), limit=80)
        if value and _HEADER_VALUE.fullmatch(value):
            found.append((label, value))
    return found


def _quota_lead(service: str, code: str) -> str:
    if code not in _QUOTA_CODES:
        return ""
    if code == "insufficient_quota":
        return f"{service} quota is exhausted."
    if code == "billing_hard_limit_reached":
        article = "An" if service[:1].lower() in "aeiou" else "A"
        return f"{article} {service} spending limit blocked the request."
    if code == "billing_not_active":
        return f"{service} billing is not active."
    return ""


def _rate_limit_message(exc: BaseException, service: str = "OpenAI") -> str:
    kind, code, message = _error_fields(exc)
    lead = _quota_lead(service, code)
    if not lead:
        scope = {"requests": "requests per minute", "tokens": "tokens per minute"}.get(kind, "")
        lead = f"{service} rate limit reached ({scope})." if scope else f"{service} rate limit reached."
        lead = f"{lead} The request can be tried again later."
    parts = [lead]
    if code:
        parts.append(f"Code: {code}.")
    if kind:
        parts.append(f"Type: {kind}.")
    if message:
        parts.append(message if message.endswith(".") else f"{message}.")
    parts.extend(f"{label}: {value}." for label, value in _rate_headers(exc))
    return " ".join(parts)


def describe_failure(exc: BaseException, service: str = "OpenAI") -> str:
    """A message safe to store, show, and log. Exception text and request headers are ignored."""
    if isinstance(exc, AuthenticationError):
        return f"The {service} API key was rejected."
    if isinstance(exc, PermissionDeniedError):
        return f"The {service} API key is not allowed to use this model."
    if isinstance(exc, RateLimitError):
        text = _rate_limit_message(exc, service)
        log.warning("%s request failed: %s", service, text)
        return text
    if isinstance(exc, APITimeoutError):
        return f"{service} did not respond in time."
    if isinstance(exc, APIConnectionError):
        return f"{service} could not be reached."
    if isinstance(exc, APIStatusError):
        return f"{service} returned an error."
    log.warning("%s request failed: %s", service, type(exc).__name__)
    return f"The {service} request failed."


def record_usage(
    db: Session,
    *,
    request_id: str,
    status: str,
    model: str,
    asset_id: int | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    total_tokens: int | None = None,
    estimated_cost: float | None = None,
    currency: str = "USD",
    provider: str = PROVIDER,
) -> ApiUsage:
    """Insert one usage row. The same request id returns the row already stored."""
    if status not in ("succeeded", "failed"):
        raise ValueError("Unknown API usage status.")
    request_id = request_id.strip()
    if not request_id:
        raise ValueError("An API usage record needs a request id.")
    existing = db.scalar(select(ApiUsage).where(ApiUsage.request_id == request_id))
    if existing is not None:
        return existing
    if input_tokens is not None and output_tokens is not None:
        if total_tokens is None:
            total_tokens = input_tokens + output_tokens
        if estimated_cost is None:
            estimated_cost = estimate_cost(model, input_tokens, output_tokens)
    row = ApiUsage(
        request_id=request_id, asset_id=asset_id, provider=provider, model=model,
        input_tokens=input_tokens, output_tokens=output_tokens, total_tokens=total_tokens,
        estimated_cost=estimated_cost, currency=currency, status=status,
    )
    try:
        with db.begin_nested():
            db.add(row)
            db.flush()
    except IntegrityError:
        found = db.scalar(select(ApiUsage).where(ApiUsage.request_id == request_id))
        if found is None:
            raise
        return found
    return row
