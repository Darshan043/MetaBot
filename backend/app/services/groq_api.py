"""Groq client for video creative analysis. The key stays on the server.

The OpenAI SDK talks to Groq's compatible endpoint. SDK retries stay off, so
each HTTP attempt makes one usage row. Prices are USD per 1,000,000 tokens from Groq's
published price for qwen/qwen3.8-27b. A model that is not listed is recorded
with no cost.
"""

import json
import logging
import re
from decimal import Decimal, ROUND_HALF_UP

from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    LengthFinishReasonError,
    OpenAI,
    PermissionDeniedError,
    RateLimitError,
    UnprocessableEntityError,
)
from sqlalchemy.orm import Session

from . import config_store, openai_api

log = logging.getLogger(__name__)

PROVIDER = "groq"
BASE_URL = "https://api.groq.com/openai/v1"
_MODEL = re.compile(r"^[A-Za-z0-9_./-]{1,80}$")
_REQUEST_ID = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
# A context-window failure is not the same thing as a malformed parameter.
_CONTEXT = (
    "context_length_exceeded",
    "context length",
    "maximum context",
    "max context",
    "token limit",
    "too many tokens",
    "request too large",
    "payload too large",
    "reduce the length",
)
# Published standard rates: (input, output) USD per 1,000,000 tokens.
STANDARD_RATES_USD_PER_MILLION: dict[str, tuple[str, str]] = {
    "qwen/qwen3.8-27b": ("0.80", "4.00"),
}
_COST_PLACES = Decimal("0.000001")


class GroqConfigError(RuntimeError):
    pass


def api_key(db: Session) -> str:
    """Return the Groq key. The OpenAI key is never used here, and this key is not logged."""
    key = str(config_store.get(db, "groq_api_key") or "").strip()
    if not key:
        raise GroqConfigError("A Groq API key is not configured.")
    return key


def model_name(db: Session) -> str:
    name = str(config_store.get(db, "groq_model") or "").strip()
    if not name:
        raise GroqConfigError("A Groq model is not configured.")
    return name


def client(db: Session) -> OpenAI:
    """One Groq request. The SDK is pointed at Groq and does not retry."""
    return OpenAI(api_key=api_key(db), base_url=BASE_URL, max_retries=0, timeout=60.0)


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Estimated cost in USD, or None when this model has no listed Groq rate."""
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts cannot be negative.")
    rates = STANDARD_RATES_USD_PER_MILLION.get(model)
    if rates is None:
        return None
    cost = (Decimal(input_tokens) * Decimal(rates[0]) + Decimal(output_tokens) * Decimal(rates[1])) / Decimal(1_000_000)
    return float(cost.quantize(_COST_PLACES, rounding=ROUND_HALF_UP))


def describe_failure(exc: BaseException, model: str = "") -> str:
    """A Groq message safe to store or show. Diagnostics go to the log, not the prompt."""
    text = _user_message(exc)
    _log_failure(exc, model)
    return text


def _user_message(exc: BaseException) -> str:
    """Keep the existing sentences for auth, quota, and network failures."""
    if isinstance(exc, (AuthenticationError, PermissionDeniedError, RateLimitError, APITimeoutError, APIConnectionError)):
        return openai_api.describe_failure(exc, service="Groq")
    if isinstance(exc, LengthFinishReasonError):
        return "The Groq response hit the token limit before the report was complete."
    status = _status_code(exc)
    if (status is not None and status >= 500) or isinstance(exc, InternalServerError):
        return _with_detail("Groq had a server error.", exc)
    if _is_context_limit(exc):
        return _with_detail("The Groq request is too large for the model.", exc)
    if _fields(exc)[1] == "json_validate_failed":
        return _json_schema_message(exc)
    if status in (400, 422) or isinstance(exc, (BadRequestError, UnprocessableEntityError)):
        return _with_detail("Groq rejected the request.", exc)
    if status == 404:
        return _with_detail("Groq could not find the requested model or endpoint.", exc)
    if status is not None:
        return _with_detail(f"Groq returned HTTP {status}.", exc, include_status=False)
    return openai_api.describe_failure(exc, service="Groq")


def _fields(exc: BaseException) -> tuple[str, str, str]:
    """Status fields only. The message is shortened so a prompt echo cannot fill the log."""
    kind, code, message = openai_api._error_fields(exc)
    return kind, code, message[:180]


# Groq's jsonschema text continues past this point. A 180-character cut lands inside "missing".
_REQUIRED_PROPERTY = re.compile(
    r"""['"]([a-z][a-z0-9_]{1,40})['"]\s+is a required property"""
    r"""|missing (?:required )?propert(?:y|ies):?\s+['"]([a-z][a-z0-9_]{1,40})['"]""",
    re.IGNORECASE,
)
_NOT_A_FIELD = frozenset({"miss", "missing", "required"})
# Names only. These match the compact response schema. Generated text is never logged.
_REPORT_FIELDS = (
    "summary", "speech_analysis", "strengths", "weaknesses", "recommendations",
)
_FINISH_REASON = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


def _provider_message(exc: BaseException) -> str:
    """The provider message with secrets removed. The failed_generation body is not read."""
    error = openai_api._error_object(exc)
    return openai_api._safe_text(openai_api._text(error.get("message")), limit=800)


def _required_property(message: str) -> str:
    """The report field Groq said was absent. A truncated 'miss' is not a field name."""
    match = _REQUIRED_PROPERTY.search(message)
    if match is None:
        return ""
    name = next(group for group in match.groups() if group).lower()
    if name in _NOT_A_FIELD:
        return ""
    return name


def _generation_facts(exc: BaseException) -> dict:
    """Whether the rejected JSON was cut off, and which required keys were absent.

    The generation text can contain the transcript, so only field names leave this function.
    """
    error = openai_api._error_object(exc)
    raw = error.get("failed_generation")
    if not isinstance(raw, str) or not raw.strip():
        return {"truncated": False, "missing": []}
    text = raw.strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return {"truncated": True, "missing": []}
    try:
        payload = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return {"truncated": True, "missing": []}
    if not isinstance(payload, dict):
        return {"truncated": True, "missing": []}
    missing = [name for name in _REPORT_FIELDS if name not in payload or payload[name] is None]
    return {"truncated": False, "missing": missing}


def _finish_reason(exc: BaseException) -> str:
    completion = getattr(exc, "completion", None)
    choices = getattr(completion, "choices", None) or []
    if not choices:
        return ""
    reason = getattr(choices[0], "finish_reason", None)
    if isinstance(reason, str) and _FINISH_REASON.fullmatch(reason):
        return reason
    return ""


def _json_schema_message(exc: BaseException) -> str:
    """Name the omitted field. Do not keep a generation echo or a word cut off at 'miss'."""
    message = _provider_message(exc)
    name = _required_property(message)
    facts = _generation_facts(exc)
    public = message.split("failed_generation", 1)[0]
    public = re.sub(r"\s*See\s*'?\s*$", "", public).strip()
    if re.search(r"/required:\s*miss\.?$", public, re.IGNORECASE):
        public = re.sub(r"\s*Error:.*$", "", public).strip()
    parts = ["Groq could not finish a valid JSON report."]
    status = _status_code(exc)
    if status is not None:
        parts.append(f"HTTP {status}.")
    code = _fields(exc)[1]
    if code:
        parts.append(f"Code: {code}.")
    if name:
        parts.append(f"Missing required field: {name}.")
    elif facts["missing"]:
        shown = ", ".join(facts["missing"][:8])
        extra = len(facts["missing"]) - 8
        if extra > 0:
            shown = f"{shown}, and {extra} more"
        parts.append(f"Missing required field: {shown}.")
    elif re.search(r"/required:\s*miss\b", message, re.IGNORECASE):
        parts.append("A required report field was omitted.")
    elif public and not facts["truncated"]:
        parts.append(public if public.endswith(".") else f"{public}.")
    elif not facts["truncated"]:
        parts.append("A required report field was omitted.")
    if facts["truncated"]:
        parts.append("The JSON object ended before it was complete.")
        if public and "Failed to generate JSON" in public:
            parts.append("Failed to generate JSON.")
    return " ".join(parts)


def _with_detail(lead: str, exc: BaseException, *, include_status: bool = True) -> str:
    _kind, code, message = _fields(exc)
    parts = [lead]
    status = _status_code(exc)
    if include_status and status is not None:
        parts.append(f"HTTP {status}.")
    if code:
        parts.append(f"Code: {code}.")
    if message:
        parts.append(message if message.endswith(".") else f"{message}.")
    return " ".join(parts)


def _is_context_limit(exc: BaseException) -> bool:
    if _status_code(exc) == 413:
        return True
    kind, code, message = _fields(exc)
    blob = f"{kind} {code} {message}".casefold()
    return any(needle in blob for needle in _CONTEXT)


def _status_code(exc: BaseException) -> int | None:
    value = getattr(exc, "status_code", None)
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if 100 <= value <= 599 else None


def _safe_id(value) -> str:
    if not isinstance(value, str):
        return ""
    text = value.strip()
    if _REQUEST_ID.fullmatch(text) and not openai_api._SECRET_TEXT.search(text):
        return text
    return ""


def _request_id(exc: BaseException) -> str:
    value = getattr(exc, "request_id", None)
    found = _safe_id(value) if isinstance(value, str) else ""
    if found:
        return found
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return ""
    return _safe_id(headers.get("x-request-id"))


def _log_failure(exc: BaseException, model: str) -> None:
    """One line. The request, its headers, and the prompt are not written."""
    kind, code, message = _fields(exc)
    if isinstance(exc, LengthFinishReasonError) and not kind:
        kind = "length_finish"
    model_text = model.strip()
    if not _MODEL.fullmatch(model_text) or openai_api._SECRET_TEXT.search(model_text):
        model_text = "-"
    status = _status_code(exc)
    format_text = "-"
    finish = "-"
    truncated = "-"
    missing = "-"
    if code == "json_validate_failed":
        facts = _generation_facts(exc)
        format_text = "json_schema strict=true"
        finish = _finish_reason(exc) or "-"
        truncated = "true" if facts["truncated"] else "false"
        missing = ",".join(facts["missing"]) or "-"
    log.warning(
        "Groq request failed provider=%s model=%s status=%s type=%s code=%s request_id=%s "
        "format=%s finish_reason=%s generation_truncated=%s missing_fields=%s message=%s",
        PROVIDER,
        model_text,
        status if status is not None else "-",
        kind or "-",
        code or "-",
        _request_id(exc) or "-",
        format_text,
        finish,
        truncated,
        missing,
        message or "-",
    )


def retry_delay(exc: BaseException) -> int | None:
    """Retry only provider-rejected rate limits; network and server failures may be uncertain."""
    if isinstance(exc, RateLimitError):
        _kind, code, _message = _fields(exc)
        if code in {"insufficient_quota", "billing_hard_limit_reached", "billing_not_active"}:
            return None
        return _retry_after_header(exc) or 60
    return None


def _retry_after_header(exc: BaseException) -> int | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    try:
        seconds = int(str(headers.get("retry-after") or "").strip())
    except ValueError:
        return None
    if seconds < 1 or seconds > 3600:
        return None
    return seconds


def record_usage(db: Session, **kwargs):
    """Store one Groq call. Cost is filled only when this model has a published rate."""
    kwargs["provider"] = PROVIDER
    input_tokens, output_tokens = kwargs.get("input_tokens"), kwargs.get("output_tokens")
    if kwargs.get("estimated_cost") is None and input_tokens is not None and output_tokens is not None:
        kwargs["estimated_cost"] = estimate_cost(str(kwargs.get("model") or ""), input_tokens, output_tokens)
    return openai_api.record_usage(db, **kwargs)
