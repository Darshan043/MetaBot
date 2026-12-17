"""TwelveLabs asynchronous visual evidence for one video file.

Whisper owns the transcript and Groq owns the final report. This module uploads
the video as a reusable TwelveLabs asset, waits for it to be ready, submits one
asynchronous Pegasus analysis task, and stores validated timestamped evidence.
"""

import hashlib
import json
import logging
import math
import mimetypes
import os
import random
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from twelvelabs import AsyncResponseFormat, TwelveLabs, VideoContext_AssetId

from ..db import SessionLocal
from ..models import AnalysisStage, Asset, utcnow
from . import config_store, storage

log = logging.getLogger(__name__)

STAGE = "twelvelabs"
MODEL = "pegasus1.6"
PROMPT_VERSION = "visual-1"
MAX_FILE_BYTES = 200 * 1024 * 1024
MAX_VIDEO_SECONDS = 2 * 60 * 60
MAX_SUBMISSION_ATTEMPTS = 3
MAX_POLL_RETRIES = 5
POLL_INTERVAL_SECONDS = 15
POLL_RETRY_MAX_SECONDS = 5 * 60
RETRY_AFTER_MAX_SECONDS = 24 * 60 * 60
STALE_AFTER = timedelta(minutes=15)
SDK_BASE_URL = "https://api.twelvelabs.io/v1.3"
MAX_OBSERVATIONS = 100
_TIMESTAMP = re.compile(
    r"(?P<hours>\d{2}):(?P<minutes>[0-5]\d):(?P<seconds>[0-5]\d)"
    r"\.(?P<fraction>\d{3})"
)
_UNCERTAIN_TIMESTAMPS = frozenset({"", "unclear", "unknown", "uncertain", "not established", "n/a"})
UNCERTAIN_SUBMISSION_MESSAGE = (
    "TwelveLabs may have accepted the request, but its task ID was not saved. "
    "Automatic resubmission is stopped; reconcile the request with TwelveLabs before retrying."
)
SUBMISSION_RETRY_AUTH_MESSAGE = (
    "A new TwelveLabs submission requires a confirmed failure and an explicit retry."
)

PROMPT = """Describe only what is visible in this video. Return JSON matching the schema.

Create a small set of sampled observations across the video. Every observation must have a
timestamp in hh:mm:ss.fff format, with exactly three digits after the decimal point (for example,
00:00:06.000). Do not use tenths, omit digits, or guess a time. Describe the scene, visible people/objects/actions, on-screen
text, branding, product or interface, transitions, and uncertainty. Use "none visible" when
text, branding, or a product/interface is not visible; use "unclear" rather than guessing.
Do not infer campaign performance, audience demographics, purchase intent, or unsupported
product claims. Speech is not part of this visual reading. The limitations field must state that
the observations are sampled and are not a complete frame-by-frame record.
"""

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "observations": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "properties": {
                    # JSON Schema has no timestamp type. Request a string and
                    # enforce the full timestamp contract in parse_evidence.
                    "timestamp": {
                        "type": "string",
                        "pattern": r"^\d{2}:[0-5]\d:[0-5]\d\.\d{3}$",
                    },
                    "scene": {"type": "string"},
                    "visible": {"type": "string"},
                    "on_screen_text": {"type": "string"},
                    "branding": {"type": "string"},
                    "product_or_interface": {"type": "string"},
                    "transition": {"type": "string"},
                    "uncertainty": {"type": "string"},
                },
                "required": [
                    "timestamp", "scene", "visible", "on_screen_text", "branding",
                    "product_or_interface", "transition", "uncertainty",
                ],
            },
        },
        "limitations": {"type": "string"},
    },
    "required": ["observations", "limitations"],
}


class TwelveLabsError(RuntimeError):
    pass


class TwelveLabsConfigError(TwelveLabsError):
    pass


def _timestamp_value(value: str) -> float:
    match = _TIMESTAMP.fullmatch(value)
    if match is None:
        raise TwelveLabsError("TwelveLabs returned a malformed or uncertain observation timestamp.")
    hours = match.group("hours")
    minutes = int(match.group("minutes"))
    seconds = int(match.group("seconds"))
    if seconds >= 60 or (hours is not None and minutes >= 60):
        raise TwelveLabsError("TwelveLabs returned an invalid observation timestamp.")
    fraction = float(f"0.{match.group('fraction')}") if match.group("fraction") else 0.0
    return int(hours or 0) * 3600 + minutes * 60 + seconds + fraction


def validate_timestamp(value: str, duration_seconds: float) -> None:
    """Require complete timestamps, ordered ranges, and bounds inside the measured clip."""
    text = str(value or "").strip()
    if text.casefold() in _UNCERTAIN_TIMESTAMPS:
        raise TwelveLabsError("TwelveLabs returned a missing or uncertain observation timestamp.")
    try:
        duration = float(duration_seconds)
    except (TypeError, ValueError):
        duration = 0.0
    if not math.isfinite(duration) or duration <= 0:
        raise TwelveLabsError("The video duration is unavailable for timestamp validation.")
    if text.count("-") > 1:
        raise TwelveLabsError("TwelveLabs returned a malformed observation timestamp range.")
    pieces = [part.strip() for part in text.split("-")]
    if len(pieces) == 1:
        start = end = _timestamp_value(pieces[0])
    elif len(pieces) == 2 and pieces[0] and pieces[1]:
        start, end = (_timestamp_value(part) for part in pieces)
        if end < start:
            raise TwelveLabsError("TwelveLabs returned an observation range whose end precedes its start.")
    else:
        raise TwelveLabsError("TwelveLabs returned a malformed observation timestamp range.")
    if start > duration or end > duration:
        raise TwelveLabsError("TwelveLabs returned an observation timestamp outside the video duration.")


class Observation(BaseModel):
    model_config = ConfigDict(extra="ignore")

    timestamp: str
    scene: str = ""
    visible: str = ""
    on_screen_text: str = ""
    branding: str = ""
    product_or_interface: str = ""
    transition: str = ""
    uncertainty: str = ""


class VisualEvidence(BaseModel):
    model_config = ConfigDict(extra="ignore")

    observations: list[Observation]
    limitations: str = ""


@dataclass(frozen=True)
class AssetReply:
    asset_id: str
    status: str
    error: Any = None


@dataclass(frozen=True)
class TaskReply:
    task_id: str
    status: str
    data: str = ""
    finish_reason: str = ""
    error: Any = None


class SdkGateway:
    """Official SDK adapter. SDK retries and redirects are disabled for writes."""

    def __init__(self, db: Session):
        key = str(config_store.get(db, "twelvelabs_api_key") or "").strip()
        if not key:
            raise TwelveLabsConfigError("A TwelveLabs API key is not configured.")
        override = os.getenv("TWELVELABS_BASE_URL")
        if override and override != SDK_BASE_URL:
            raise TwelveLabsConfigError("The TwelveLabs API base URL override is not supported.")
        self._secret = key
        self._client = TwelveLabs(
            api_key=key,
            base_url=SDK_BASE_URL,
            timeout=120,
            follow_redirects=False,
        )

    def upload(self, path: Path, filename: str, *, idempotency_key: str) -> AssetReply:
        content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        with path.open("rb") as handle:
            asset = self._client.assets.create(
                method="direct",
                file=(filename, handle, content_type),
                filename=filename,
                enable_hls=False,
                enable_thumbnail=False,
                request_options={
                    "timeout_in_seconds": 120,
                    "max_retries": 0,
                    "additional_headers": {"Idempotency-Key": idempotency_key},
                },
            )
        return _asset_reply(asset)

    def get_asset(self, asset_id: str) -> AssetReply:
        return _asset_reply(self._client.assets.retrieve(
            asset_id,
            request_options={"timeout_in_seconds": 60, "max_retries": 0},
        ))

    def analyse(self, asset_id: str, *, custom_id: str, idempotency_key: str) -> TaskReply:
        task = self._client.analyze_async.tasks.create(
            model_name=MODEL,
            custom_id=custom_id,
            video=VideoContext_AssetId(asset_id=asset_id),
            prompt=PROMPT,
            analysis_mode="general",
            temperature=0,
            max_tokens=4096,
            response_format=AsyncResponseFormat(
                type="json_schema",
                json_schema={"name": "metabot_visual_evidence", "schema": RESPONSE_SCHEMA},
            ),
            request_options={
                "timeout_in_seconds": 120,
                "max_retries": 0,
                "additional_headers": {"Idempotency-Key": idempotency_key},
            },
        )
        return _task_reply(task)

    def fetch(self, task_id: str) -> TaskReply:
        return _task_reply(self._client.analyze_async.tasks.retrieve(
            task_id,
            request_options={"timeout_in_seconds": 60, "max_retries": 0},
        ))


def _value(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _asset_reply(value: Any) -> AssetReply:
    return AssetReply(
        asset_id=str(_value(value, "id", "") or ""),
        status=str(_value(value, "status", "") or "").lower(),
        error=_value(value, "error"),
    )


def _task_reply(value: Any) -> TaskReply:
    result = _value(value, "result")
    return TaskReply(
        task_id=str(_value(value, "task_id", "") or ""),
        status=str(_value(value, "status", "") or "").lower(),
        data=str(_value(result, "data", "") or ""),
        finish_reason=str(_value(result, "finish_reason", "") or "").lower(),
        error=_value(value, "error"),
    )


def content_key(model: str, file_sha256: str) -> str:
    return hashlib.sha256(f"{PROMPT_VERSION}\n{model}\n{file_sha256}".encode()).hexdigest()


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_evidence(raw: str, duration_seconds: float) -> dict:
    try:
        payload = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as exc:
        raise TwelveLabsError("TwelveLabs returned a response that could not be read.") from exc
    try:
        evidence = VisualEvidence.model_validate(payload)
    except ValidationError as exc:
        raise TwelveLabsError("TwelveLabs returned a response that could not be read.") from exc
    if not evidence.observations or len(evidence.observations) > MAX_OBSERVATIONS:
        raise TwelveLabsError("TwelveLabs returned no observations or too many observations.")

    observations = []
    for item in evidence.observations:
        timestamp = item.timestamp.strip()
        try:
            validate_timestamp(timestamp, duration_seconds)
        except TwelveLabsError as exc:
            raise TwelveLabsError("TwelveLabs returned a missing, invalid, or out-of-range timestamp.") from exc
        observations.append({
            "timestamp": timestamp,
            "scene": _bounded_text(item.scene, "unclear"),
            "visible": _bounded_text(item.visible, "unclear"),
            "on_screen_text": _bounded_text(item.on_screen_text, "none visible"),
            "branding": _bounded_text(item.branding, "none visible"),
            "product_or_interface": _bounded_text(item.product_or_interface, "none visible"),
            "transition": _bounded_text(item.transition, "not established"),
            "uncertainty": _bounded_text(item.uncertainty, "unclear"),
        })
    limitations = _bounded_text(
        evidence.limitations,
        "These observations are sampled. They are not a complete frame-by-frame record.",
    )
    return {
        "observations": observations,
        "limitations": limitations,
        "sampling_note": "These observations are sampled. They are not a complete frame-by-frame record.",
    }


def _bounded_text(value: Any, fallback: str) -> str:
    text = str(value or "").strip()
    return (text or fallback)[:2000]


def queue(db: Session, asset: Asset, *, duration_seconds: float) -> AnalysisStage:
    path = storage.resolve(asset.file_path or "")
    if (
        path is None or asset.kind != "video" or asset.preview_only
        or path.suffix.lower() not in storage.VIDEO_EXTENSIONS
    ):
        raise TwelveLabsError("Only a full video file can be queued for TwelveLabs.")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise TwelveLabsError("TwelveLabs direct uploads are limited to 200 MB.")
    if duration_seconds <= 0 or duration_seconds > MAX_VIDEO_SECONDS:
        raise TwelveLabsError("TwelveLabs analysis requires a video no longer than two hours.")

    digest = file_digest(path)
    key = content_key(MODEL, digest)
    existing = db.scalar(select(AnalysisStage).where(
        AnalysisStage.asset_id == asset.id,
        AnalysisStage.stage == STAGE,
        AnalysisStage.content_key == key,
    ))
    if existing is not None:
        return existing
    stage = AnalysisStage(
        asset_id=asset.id,
        file_sha256=digest,
        stage=STAGE,
        status="pending",
        model=MODEL,
        content_key=key,
        result={
            "phase": "asset_upload",
            "duration_seconds": float(duration_seconds),
            "asset_upload_attempts": 0,
            "analysis_submit_attempts": 0,
            "poll_retries": 0,
            "submission_state": "not_started",
        },
        safe_error="",
    )
    db.add(stage)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        existing = db.scalar(select(AnalysisStage).where(
            AnalysisStage.asset_id == asset.id,
            AnalysisStage.stage == STAGE,
            AnalysisStage.content_key == key,
        ))
        if existing is None:
            raise
        return existing
    db.refresh(stage)
    return stage


def submission_uncertain(stage: AnalysisStage) -> bool:
    return str((stage.result or {}).get("submission_state") or "") == "uncertain"


def authorize_read_again(db: Session, asset: Asset) -> None:
    """Authorize one explicit retry after a confirmed rejection/failure only."""
    path = storage.resolve(asset.file_path or "")
    if path is None:
        return
    digest = file_digest(path)
    stage = db.scalar(select(AnalysisStage).where(
        AnalysisStage.asset_id == asset.id,
        AnalysisStage.stage == STAGE,
        AnalysisStage.file_sha256 == digest,
    ).order_by(AnalysisStage.id.desc()).limit(1))
    if stage is None or stage.status == "ready":
        return
    result = dict(stage.result or {})
    if result.get("submission_state") == "uncertain":
        raise TwelveLabsError(UNCERTAIN_SUBMISSION_MESSAGE)
    if stage.remote_id and result.get("phase") == "analysis_poll":
        stage.status = "pending"
        result.pop("next_poll_at", None)
        result["poll_retries"] = 0
        stage.result = result
        db.commit()
        return
    if result.get("phase") == "asset_poll" and result.get("asset_id"):
        stage.status = "pending"
        result.pop("next_poll_at", None)
        result["poll_retries"] = 0
        stage.result = result
        db.commit()
        return
    if result.get("submission_state") not in {"confirmed_rejection", "confirmed_failure"}:
        raise TwelveLabsError(SUBMISSION_RETRY_AUTH_MESSAGE)
    attempt_key = "analysis_submit_attempts" if result.get("phase") in {
        "analysis_submit", "analysis_failed",
    } else "asset_upload_attempts"
    if int(result.get(attempt_key) or 0) >= MAX_SUBMISSION_ATTEMPTS:
        raise TwelveLabsError("The maximum number of TwelveLabs submissions has been reached.")

    if attempt_key == "analysis_submit_attempts":
        if stage.remote_id:
            _append_history(result, "previous_task_ids", stage.remote_id)
        stage.remote_id = ""
        result["phase"] = "analysis_submit"
    else:
        if result.get("asset_id"):
            _append_history(result, "previous_asset_ids", result["asset_id"])
        result.pop("asset_id", None)
        result["phase"] = "asset_upload"
    result["resubmission_authorized"] = True
    result["submission_state"] = "retry_authorized"
    result.pop("next_poll_at", None)
    result["poll_retries"] = 0
    stage.result = result
    stage.status = "pending"
    stage.safe_error = ""
    db.commit()


def _append_history(result: dict, key: str, value: str) -> None:
    entries = list(result.get(key) or [])
    entries.append(str(value))
    result[key] = entries[-5:]


def _http_status(error: Any) -> int | None:
    status = _value(error, "status_code")
    if status is None:
        status = _value(_value(error, "response"), "status_code")
    try:
        return int(status) if status is not None else None
    except (TypeError, ValueError):
        return None


def _confirmed_rejection(status: int | None) -> bool:
    return status is not None and 400 <= status < 500 and status not in {408, 409}


def _redact(value: Any, secret: str = "") -> str:
    text = str(value or "")
    if secret:
        text = text.replace(secret, "[redacted]")
    text = re.sub(r"(?i)\bBearer\s+\S+", "Bearer [redacted]", text)
    text = re.sub(
        r"(?i)(x-api-key|api[_ -]?key|authorization|access[_ -]?token|secret)\s*[:=]\s*[^,\s]+",
        r"\1=[redacted]",
        text,
    )
    text = re.sub(r"https?://\S+", "[redacted-url]", text)
    text = re.sub(r"(?i)\b[A-Z]:\\[^\s,;]+", "[redacted-path]", text)
    return text[:500]


def _diagnostic(error: Any, secret: str = "") -> dict:
    status = _http_status(error)
    detail: Any = None
    for attribute in ("body", "details", "message"):
        detail = _value(error, attribute)
        if detail:
            break
    response = _value(error, "response")
    if not detail and response is not None:
        try:
            detail = response.json()
        except Exception:
            detail = None
    if isinstance(detail, dict):
        detail = detail.get("message") or detail.get("error") or detail.get("detail") or detail
    if not detail and isinstance(error, BaseException):
        detail = str(error)
    return {
        "status_code": status,
        "error_type": type(error).__name__,
        "message": _redact(detail or "Provider diagnostic unavailable.", secret),
        "retry_after_seconds": _retry_after_seconds(error),
    }


def _retry_after_seconds(error: Any) -> int | None:
    response = _value(error, "response")
    headers = _value(response, "headers") or _value(error, "headers")
    if headers is None or not hasattr(headers, "get"):
        return None
    value = headers.get("retry-after") or headers.get("Retry-After")
    if value is None:
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        try:
            retry_at = parsedate_to_datetime(str(value))
        except (TypeError, ValueError, OverflowError):
            return None
        if retry_at.tzinfo is not None:
            retry_at = retry_at.astimezone(timezone.utc).replace(tzinfo=None)
        seconds = (retry_at - utcnow()).total_seconds()
    if not math.isfinite(seconds):
        return None
    return max(0, min(int(math.ceil(seconds)), RETRY_AFTER_MAX_SECONDS))


def _diagnostic_text(diagnostic: dict) -> str:
    status = diagnostic.get("status_code")
    suffix = f" (HTTP {status})" if status is not None else ""
    return f"TwelveLabs request failed{suffix}: {diagnostic['message']}"[:600]


def _record_diagnostic(stage: AnalysisStage, phase: str, diagnostic: dict) -> dict:
    result = dict(stage.result or {})
    diagnostics = dict(result.get("diagnostics") or {})
    diagnostics[phase] = diagnostic
    result["diagnostics"] = diagnostics
    stage.result = result
    stage.safe_error = _diagnostic_text(diagnostic)
    return result


def _begin_submission(stage: AnalysisStage, phase: str) -> bool:
    result = dict(stage.result or {})
    attempts_key = "asset_upload_attempts" if phase == "asset_upload" else "analysis_submit_attempts"
    attempts = int(result.get(attempts_key) or 0)
    if attempts >= MAX_SUBMISSION_ATTEMPTS:
        stage.status = "failed"
        stage.safe_error = "The maximum number of TwelveLabs submissions has been reached."
        result["submission_state"] = "confirmed_failure"
        stage.result = result
        return False
    if attempts and not result.pop("resubmission_authorized", False):
        stage.status = "failed"
        stage.safe_error = SUBMISSION_RETRY_AUTH_MESSAGE
        stage.result = result
        return False
    result[attempts_key] = attempts + 1
    result["submission_state"] = "in_progress"
    result["phase"] = phase
    result[f"{phase}_started_at"] = utcnow().isoformat()
    result.pop("next_poll_at", None)
    stage.result = result
    return True


def _asset_filename(stage: AnalysisStage, path: Path) -> str:
    return f"metabot-{stage.file_sha256[:16]}{path.suffix.lower()}"


def _idempotency_key(stage: AnalysisStage, operation: str, attempt: int) -> str:
    return f"metabot-{stage.id}-{operation}-{attempt}-{stage.content_key[:12]}"


def _custom_id(stage: AnalysisStage, attempt: int) -> str:
    return f"metabot-{stage.id}-{attempt}"


def _finish_create_failure(
    stage_id: int, phase: str, error: Any, secret: str, session_factory,
) -> None:
    diagnostic = _diagnostic(error, secret)
    status = diagnostic["status_code"]
    with session_factory() as db:
        stage = db.get(AnalysisStage, stage_id)
        if stage is None:
            return
        result = _record_diagnostic(stage, phase, diagnostic)
        if _confirmed_rejection(status):
            result["submission_state"] = "confirmed_rejection"
            result["phase"] = phase
            stage.status = "failed"
        else:
            result["submission_state"] = "uncertain"
            result["phase"] = f"{phase}_uncertain"
            stage.status = "failed"
        stage.result = result
        _fail_waiting_asset(db, stage)
        db.commit()
    log.warning("TwelveLabs %s failed for stage %s (%s)", phase, stage_id, type(error).__name__)


def _schedule(stage: AnalysisStage, result: dict, delay: int) -> None:
    result["next_poll_at"] = (utcnow() + timedelta(seconds=delay)).isoformat()
    stage.result = result
    stage.status = "pending"
    stage.updated_at = utcnow()


def _poll_backoff_seconds(retries: int) -> int:
    base = min(POLL_INTERVAL_SECONDS * (2 ** max(0, retries - 1)), POLL_RETRY_MAX_SECONDS)
    jittered = round(base * random.uniform(0.5, 1.5))
    return max(1, min(int(jittered), POLL_RETRY_MAX_SECONDS))


def _is_due(result: dict, now: datetime | None = None) -> bool:
    stamp = result.get("next_poll_at")
    if not stamp:
        return True
    try:
        return datetime.fromisoformat(str(stamp)) <= (now or utcnow())
    except ValueError:
        return True


def _claim(stage_id: int, session_factory=SessionLocal) -> bool:
    with session_factory() as db:
        found = db.execute(
            update(AnalysisStage)
            .where(
                AnalysisStage.id == stage_id,
                AnalysisStage.stage == STAGE,
                AnalysisStage.status == "pending",
            )
            .values(status="running", updated_at=utcnow())
            .returning(AnalysisStage.id)
        ).first()
        db.commit()
        return found is not None


def _claim_next(session_factory=SessionLocal) -> int | None:
    with session_factory() as db:
        rows = list(db.scalars(
            select(AnalysisStage)
            .where(AnalysisStage.stage == STAGE, AnalysisStage.status == "pending")
            .order_by(AnalysisStage.id)
        ))
        for stage in rows:
            if not _is_due(stage.result or {}):
                continue
            found = db.execute(
                update(AnalysisStage)
                .where(
                    AnalysisStage.id == stage.id,
                    AnalysisStage.stage == STAGE,
                    AnalysisStage.status == "pending",
                )
                .values(status="running", updated_at=utcnow())
                .returning(AnalysisStage.id)
            ).first()
            db.commit()
            if found is not None:
                return stage.id
    return None


def _mark_local_failure(stage_id: int, message: str, session_factory) -> None:
    with session_factory() as db:
        stage = db.get(AnalysisStage, stage_id)
        if stage is None:
            return
        result = dict(stage.result or {})
        result["submission_state"] = "not_sent"
        result["phase"] = "failed"
        stage.result = result
        stage.status = "failed"
        stage.safe_error = message[:600]
        _fail_waiting_asset(db, stage)
        db.commit()


def _fail_waiting_asset(db: Session, stage: AnalysisStage) -> None:
    asset = db.get(Asset, stage.asset_id)
    if asset is not None and asset.analysis_status == "waiting":
        asset.analysis_status = "failed"
        asset.analysis_error = stage.safe_error or "TwelveLabs visual analysis failed."


def advance(gateway=None, session_factory=SessionLocal) -> int | None:
    """Perform at most one upload, status read, analysis submission, or poll."""
    stage_id = _claim_next(session_factory)
    if stage_id is None:
        return None

    with session_factory() as db:
        stage = db.get(AnalysisStage, stage_id)
        asset = db.get(Asset, stage.asset_id) if stage is not None else None
        path = storage.resolve(asset.file_path or "") if asset is not None else None
        result = dict(stage.result or {}) if stage is not None else {}
        phase = str(result.get("phase") or "asset_upload")
        duration = float(result.get("duration_seconds") or 0)
        if stage is None or asset is None:
            if stage is not None:
                stage.status = "failed"
                stage.safe_error = "The creative no longer exists."
                db.commit()
            return stage_id
        if path is None or not path.is_file():
            _mark_local_failure(stage_id, "The video file is missing; no TwelveLabs request was sent.", session_factory)
            return stage_id
        try:
            active_gateway = gateway or SdkGateway(db)
        except TwelveLabsConfigError as exc:
            _mark_local_failure(stage_id, str(exc), session_factory)
            return stage_id

        if phase in {"asset_upload", "analysis_submit"}:
            if not _begin_submission(stage, phase):
                db.commit()
                return stage_id
            attempt = int((stage.result or {}).get(
                "asset_upload_attempts" if phase == "asset_upload" else "analysis_submit_attempts",
            ) or 1)
            asset_id = str((stage.result or {}).get("asset_id") or "")
            stage_view = {
                "id": stage.id,
                "file_sha256": stage.file_sha256,
                "content_key": stage.content_key,
            }
            if phase == "analysis_submit" and not asset_id:
                stage.status = "failed"
                stage.safe_error = "TwelveLabs asset ID is missing; no analysis request was sent."
                db.commit()
                return stage_id
            db.commit()
        else:
            attempt = 0
            asset_id = str(result.get("asset_id") or "")
            stage_view = {
                "id": stage.id,
                "file_sha256": stage.file_sha256,
                "content_key": stage.content_key,
            }
            task_id = str(stage.remote_id or "")

    try:
        if phase == "asset_upload":
            reply = active_gateway.upload(
                path,
                _asset_filename(stage, path),
                idempotency_key=_idempotency_key(stage, "asset", attempt),
            )
            if not reply.asset_id:
                raise RuntimeError("TwelveLabs returned an asset response without an ID.")
            with session_factory() as db:
                stage = db.get(AnalysisStage, stage_id)
                if stage is not None:
                    result = dict(stage.result or {})
                    result["asset_id"] = reply.asset_id
                    result["phase"] = "asset_poll"
                    result["submission_state"] = "accepted"
                    result.pop("next_poll_at", None)
                    stage.result = result
                    stage.status = "pending"
                    stage.safe_error = ""
                    db.commit()
        elif phase == "asset_poll":
            if not asset_id:
                _mark_local_failure(stage_id, "TwelveLabs asset ID is missing; no new request was sent.", session_factory)
                return stage_id
            reply = active_gateway.get_asset(asset_id)
            with session_factory() as db:
                stage = db.get(AnalysisStage, stage_id)
                if stage is not None:
                    result = dict(stage.result or {})
                    if reply.status == "ready":
                        result["phase"] = "analysis_submit"
                        result["submission_state"] = "not_started"
                        result.pop("next_poll_at", None)
                        stage.status = "pending"
                        stage.result = result
                    elif reply.status == "failed":
                        diagnostic = _diagnostic(reply.error, getattr(active_gateway, "_secret", ""))
                        result = _record_diagnostic(stage, "asset_processing", diagnostic)
                        result["phase"] = "asset_failed"
                        result["submission_state"] = "confirmed_failure"
                        stage.result = result
                        stage.status = "failed"
                        _fail_waiting_asset(db, stage)
                    else:
                        _schedule(stage, result, POLL_INTERVAL_SECONDS)
                    db.commit()
        elif phase == "analysis_submit":
            reply = active_gateway.analyse(
                asset_id,
                custom_id=_custom_id_for(stage_view, attempt),
                idempotency_key=_idempotency_key_for(stage_view, "analysis", attempt),
            )
            if not reply.task_id:
                raise RuntimeError("TwelveLabs returned an analysis response without a task ID.")
            with session_factory() as db:
                stage = db.get(AnalysisStage, stage_id)
                if stage is not None:
                    result = dict(stage.result or {})
                    stage.remote_id = reply.task_id
                    result["phase"] = "analysis_poll"
                    result["submission_state"] = "accepted"
                    result["poll_retries"] = 0
                    result.pop("next_poll_at", None)
                    stage.result = result
                    stage.status = "pending"
                    stage.safe_error = ""
                    db.commit()
        elif phase == "analysis_poll":
            if not task_id:
                _mark_local_failure(stage_id, "TwelveLabs task ID is missing; no new request was sent.", session_factory)
                return stage_id
            reply = active_gateway.fetch(task_id)
            with session_factory() as db:
                stage = db.get(AnalysisStage, stage_id)
                if stage is not None:
                    result = dict(stage.result or {})
                    if reply.status in {"queued", "pending", "processing"}:
                        _schedule(stage, result, POLL_INTERVAL_SECONDS)
                    elif reply.status == "ready":
                        if reply.finish_reason != "stop" or reply.error:
                            result = _record_diagnostic(
                                stage, "analysis_result",
                                {
                                    "status_code": None,
                                    "error_type": "IncompleteResult",
                                    "message": _redact(
                                        reply.error or "TwelveLabs response was incomplete."
                                    ),
                                },
                            )
                            result["phase"] = "analysis_failed"
                            result["submission_state"] = "confirmed_failure"
                            stage.result = result
                            stage.status = "failed"
                            _fail_waiting_asset(db, stage)
                        else:
                            try:
                                evidence = parse_evidence(reply.data, duration)
                            except TwelveLabsError as exc:
                                result = _record_diagnostic(
                                    stage, "analysis_result",
                                    {"status_code": None, "error_type": type(exc).__name__,
                                     "message": _redact(exc)},
                                )
                                result["phase"] = "analysis_failed"
                                result["submission_state"] = "confirmed_failure"
                                stage.result = result
                                stage.status = "failed"
                                stage.safe_error = str(exc)[:600]
                                _fail_waiting_asset(db, stage)
                            else:
                                result.update(evidence)
                                result["phase"] = "ready"
                                result["submission_state"] = "completed"
                                result.pop("next_poll_at", None)
                                stage.result = result
                                stage.status = "ready"
                                stage.safe_error = ""
                    elif reply.status in {"failed", "canceled"}:
                        diagnostic = _diagnostic(reply.error, getattr(active_gateway, "_secret", ""))
                        result = _record_diagnostic(stage, "analysis_task", diagnostic)
                        result["phase"] = "analysis_failed"
                        result["submission_state"] = "confirmed_failure"
                        stage.result = result
                        stage.status = "failed"
                        _fail_waiting_asset(db, stage)
                    else:
                        diagnostic = {
                            "status_code": None,
                            "error_type": "InvalidTaskStatus",
                            "message": "TwelveLabs returned an unsupported task status.",
                        }
                        result = _record_diagnostic(stage, "analysis_task", diagnostic)
                        result["phase"] = "analysis_poll_failed"
                        result["submission_state"] = "poll_failed"
                        stage.result = result
                        stage.status = "failed"
                        _fail_waiting_asset(db, stage)
                    db.commit()
        else:
            _mark_local_failure(stage_id, "The saved TwelveLabs stage has an unsupported phase.", session_factory)
    except Exception as exc:
        if phase in {"asset_upload", "analysis_submit"}:
            _finish_create_failure(
                stage_id, phase, exc, getattr(active_gateway, "_secret", ""), session_factory,
            )
        else:
            _finish_poll_failure(stage_id, phase, exc, getattr(active_gateway, "_secret", ""), session_factory)
    return stage_id


def _custom_id_for(stage: dict, attempt: int) -> str:
    return f"metabot-{stage['id']}-{attempt}"


def _idempotency_key_for(stage: dict, operation: str, attempt: int) -> str:
    return f"metabot-{stage['id']}-{operation}-{attempt}-{stage['content_key'][:12]}"


def _finish_poll_failure(stage_id: int, phase: str, error: Any, secret: str, session_factory) -> None:
    diagnostic = _diagnostic(error, secret)
    status = diagnostic["status_code"]
    retryable_response = status is None or status in {408, 429} or status >= 500
    with session_factory() as db:
        stage = db.get(AnalysisStage, stage_id)
        if stage is None:
            return
        result = _record_diagnostic(stage, phase, diagnostic)
        retries = int(result.get("poll_retries") or 0)
        if retryable_response and retries < MAX_POLL_RETRIES:
            retries += 1
            result["poll_retries"] = retries
            delay = _poll_backoff_seconds(retries)
            retry_after = diagnostic.get("retry_after_seconds")
            if isinstance(retry_after, int):
                delay = max(delay, retry_after)
            _schedule(stage, result, delay)
        else:
            result["poll_exhausted_phase"] = phase
            result["phase"] = phase
            result["submission_state"] = "poll_failed"
            stage.result = result
            stage.status = "failed"
            _fail_waiting_asset(db, stage)
        db.commit()
    log.warning("TwelveLabs poll failed for stage %s (%s)", stage_id, type(error).__name__)


def release_stale(db: Session, now: datetime | None = None) -> int:
    cutoff = (now or utcnow()) - STALE_AFTER
    rows = list(db.scalars(select(AnalysisStage).where(
        AnalysisStage.stage == STAGE,
        AnalysisStage.status == "running",
        AnalysisStage.updated_at < cutoff,
    )))
    return _release_interrupted_rows(db, rows, now or utcnow())


def release_interrupted(db: Session) -> int:
    rows = list(db.scalars(select(AnalysisStage).where(
        AnalysisStage.stage == STAGE,
        AnalysisStage.status == "running",
    )))
    return _release_interrupted_rows(db, rows, utcnow())


def _release_interrupted_rows(db: Session, rows: list[AnalysisStage], now: datetime) -> int:
    released = 0
    for stage in rows:
        result = dict(stage.result or {})
        phase = result.get("phase")
        uncertain_upload = (
            phase == "asset_upload" and bool(result.get("asset_upload_started_at"))
            and not result.get("asset_id")
        )
        uncertain_analysis = (
            phase == "analysis_submit" and bool(result.get("analysis_submit_started_at"))
            and not stage.remote_id
        )
        if uncertain_upload or uncertain_analysis:
            result["phase"] = f"{phase}_uncertain"
            result["submission_state"] = "uncertain"
            stage.safe_error = UNCERTAIN_SUBMISSION_MESSAGE
            stage.status = "failed"
            _fail_waiting_asset(db, stage)
        else:
            result.pop("next_poll_at", None)
            stage.status = "pending"
        stage.result = result
        stage.updated_at = now
        released += 1
    db.commit()
    return released
