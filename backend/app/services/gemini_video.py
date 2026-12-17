"""Gemini visual evidence for one video file.

Whisper still owns the stored transcript, and Groq still owns the creative report.
Read again queues one stage for a full video. The report pipeline does not.
This module only uploads the original video, waits for the Files API to mark it
ACTIVE, and stores timestamped visual observations on analysis_stages.

A worker tick with no Gemini stage does no remote work. Each call of advance()
performs one remote step and returns. File processing is polled on later ticks.
There is no sleep in this module.
"""

import hashlib
import json
import logging
import math
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

from google.genai import errors as genai_errors
from pydantic import BaseModel, ConfigDict, ValidationError
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..db import SessionLocal
from ..models import AnalysisStage, Asset, CreativeAnalysis, utcnow
from . import gemini_api, storage

log = logging.getLogger(__name__)

STAGE = "gemini"
PROMPT_VERSION = "visual-1"
# Files API: uploaded files are deleted after 48 hours.
FILE_TTL = timedelta(hours=48)
MAX_ATTEMPTS = 3
RETRY_BASE_SECONDS = 30
RETRY_MAX_SECONDS = 15 * 60
RETRY_AFTER_MAX_SECONDS = 24 * 60 * 60
_TIMESTAMP = re.compile(
    r"(?:(?P<hours>\d{2}):)?(?P<minutes>\d{2,}):(?P<seconds>\d{2})"
    r"(?:\.(?P<fraction>\d{1,3}))?"
)
_UNCERTAIN_TIMESTAMPS = frozenset({"", "unclear", "unknown", "uncertain", "not established", "n/a"})
_UNCLEAR = "unclear"
_NONE = "none visible"
UNCERTAIN_SUBMISSION_MESSAGE = (
    "Gemini may have accepted the visual analysis, but its interaction ID was not saved. "
    "Automatic resubmission is stopped. Verify the request in Gemini before retrying."
)
SUBMISSION_RETRY_AUTH_MESSAGE = (
    "A new Gemini submission requires a confirmed rejection and an explicit retry."
)

PROMPT = """Describe only what is visible in this video. Return JSON that matches the schema.

Every observation needs a timestamp. Use MM:SS, or a range such as MM:SS-MM:SS, for the moment you are describing.

For each observation:
- scene: the shot you can see at that timestamp
- visible: people, objects, and actions that are visibly present
- on_screen_text: words shown on screen, or "none visible"
- branding: logos or brand marks you can see, or "none visible"
- product_or_interface: a product or interface you can see, or "none visible"
- transition: a visual change only when the picture supports it, otherwise "not established"
- uncertainty: details that are unreadable, cropped, too small, or unclear. Write "unclear" instead of guessing.

Do not infer campaign performance, audience demographics, purchase intent, or product claims that are not written on screen.
Do not say the video was understood frame by frame. This is a sampled reading.
Speech is not part of this reading.
The limitations field must say that the observations are sampled and are not a complete frame-by-frame record.
"""

SAMPLING_NOTE = "These observations are sampled from the video. They are not a complete frame-by-frame record."

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "observations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "timestamp": {"type": "string"},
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


class GeminiError(RuntimeError):
    pass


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
class RemoteFile:
    name: str
    uri: str
    state: str
    display_name: str
    mime_type: str
    expiration_time: datetime | None = None
    create_time: datetime | None = None


@dataclass(frozen=True)
class ModelReply:
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    interaction_id: str = ""
    status: str = ""


class SdkGateway:
    """Official Files API plus one background Interactions reading."""

    def __init__(self, db: Session):
        self._client = gemini_api.client(db)
        self.model = gemini_api.model_name(db)

    def find(self, display_name: str) -> RemoteFile | None:
        seen = 0
        for item in self._client.files.list(config={"page_size": 100}):
            seen += 1
            if (item.display_name or "") == display_name:
                return _as_remote(item)
            if seen >= 2000:
                break
        return None

    def upload(self, path: Path, display_name: str, mime_type: str) -> RemoteFile:
        uploaded = self._client.files.upload(
            file=path,
            config={"display_name": display_name, "mime_type": mime_type},
        )
        return _as_remote(uploaded)

    def get(self, name: str) -> RemoteFile:
        return _as_remote(self._client.files.get(name=name))

    def analyse(self, *, model: str, uri: str, mime_type: str, stage_label: str) -> ModelReply:
        """Submit one background reading. The caller polls interactions.get on later ticks."""
        interaction = self._client.interactions.create(
            model=model,
            input=[
                {"type": "video", "uri": uri, "mime_type": mime_type},
                {"type": "text", "text": PROMPT},
            ],
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": RESPONSE_SCHEMA,
            },
            generation_config={"temperature": 0},
            labels={"metabot_stage": stage_label},
            background=True,
        )
        return _reply_from_interaction(interaction)

    def fetch(self, interaction_id: str) -> ModelReply:
        """Read one interaction. This does not submit the video again."""
        return _reply_from_interaction(self._client.interactions.get(interaction_id))


def content_key(model: str, file_sha256: str) -> str:
    return hashlib.sha256(f"{PROMPT_VERSION}\n{model}\n{file_sha256}".encode()).hexdigest()


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def display_name_for(file_sha256: str) -> str:
    return f"mb-{file_sha256}"


def mime_type_for(path: Path) -> str:
    if path.suffix.lower() == ".mov":
        return "video/mov"
    return "video/mp4"


def _timestamp_value(value: str) -> float:
    match = _TIMESTAMP.fullmatch(value)
    if match is None:
        raise GeminiError("Gemini returned a malformed or uncertain observation timestamp.")
    hours = match.group("hours")
    minutes = int(match.group("minutes"))
    seconds = int(match.group("seconds"))
    if seconds >= 60 or (hours is not None and minutes >= 60):
        raise GeminiError("Gemini returned an invalid observation timestamp.")
    fraction = float(f"0.{match.group('fraction')}") if match.group("fraction") else 0.0
    return (int(hours or 0) * 3600) + (minutes * 60) + seconds + fraction


def validate_timestamp(value: str, duration_seconds: float) -> None:
    """Require complete timestamp(s), ordered ranges, and bounds within the clip."""
    text = str(value or "").strip()
    if text.casefold() in _UNCERTAIN_TIMESTAMPS:
        raise GeminiError("Gemini returned a missing or uncertain observation timestamp.")
    try:
        duration = float(duration_seconds)
    except (TypeError, ValueError):
        duration = 0.0
    if not math.isfinite(duration) or duration <= 0:
        raise GeminiError("The video duration is unavailable for timestamp validation.")
    if text.count("-") > 1:
        raise GeminiError("Gemini returned a malformed observation timestamp range.")
    pieces = [part.strip() for part in text.split("-")]
    if len(pieces) == 1:
        start = _timestamp_value(pieces[0])
        end = start
    elif len(pieces) == 2 and pieces[0] and pieces[1]:
        start, end = (_timestamp_value(part) for part in pieces)
        if end < start:
            raise GeminiError("Gemini returned an observation range whose end precedes its start.")
    else:
        raise GeminiError("Gemini returned a malformed observation timestamp range.")
    if start > duration or end > duration:
        raise GeminiError("Gemini returned an observation timestamp outside the video duration.")


def parse_evidence(raw: str, duration_seconds: float) -> dict:
    """Validate visual observations. Extra fields, including inferences, are dropped."""
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise GeminiError("Gemini returned a response that could not be read.") from exc
    try:
        evidence = VisualEvidence.model_validate(payload)
    except ValidationError as exc:
        if any(error.get("loc", ())[-1:] == ("timestamp",) for error in exc.errors()):
            raise GeminiError("Gemini returned an observation with a missing or invalid timestamp.") from exc
        raise GeminiError("Gemini returned a response that could not be read.") from exc
    if not evidence.observations:
        raise GeminiError("Gemini returned no timestamped observations.")
    observations = []
    for item in evidence.observations:
        timestamp = item.timestamp.strip()
        validate_timestamp(timestamp, duration_seconds)
        observations.append({
            "timestamp": timestamp,
            "scene": _text(item.scene, _UNCLEAR),
            "visible": _text(item.visible, _UNCLEAR),
            "on_screen_text": _text(item.on_screen_text, _NONE),
            "branding": _text(item.branding, _NONE),
            "product_or_interface": _text(item.product_or_interface, _NONE),
            "transition": _text(item.transition, "not established"),
            "uncertainty": _text(item.uncertainty, _UNCLEAR),
        })
    limitations = _text(evidence.limitations, SAMPLING_NOTE)
    return {
        "observations": observations,
        "limitations": limitations,
        "sampling_note": SAMPLING_NOTE,
    }


def queue(db: Session, asset: Asset, *, duration_seconds: float | None = None) -> AnalysisStage:
    """Create one pending Gemini stage for this file and model. An existing stage is reused."""
    path = storage.resolve(asset.file_path or "")
    if path is None or asset.kind != "video" or asset.preview_only or path.suffix.lower() not in storage.VIDEO_EXTENSIONS:
        raise GeminiError("Only a full video file can be queued for Gemini.")
    model = gemini_api.model_name(db)
    digest = file_digest(path)
    key = content_key(model, digest)
    existing = _existing(db, asset.id, key)
    if existing is not None:
        return existing
    speech_record = db.get(CreativeAnalysis, asset.id)
    speech_data = (speech_record.data or {}) if speech_record is not None else {}
    duration = duration_seconds if duration_seconds is not None else speech_data.get("duration_seconds")
    if not (str(speech_data.get("transcript") or "").strip()
            or str(speech_data.get("transcript_note") or "").strip()):
        raise GeminiError("Whisper speech must be saved before Gemini analysis is queued.")
    try:
        duration = float(duration)
    except (TypeError, ValueError):
        duration = 0.0
    if not math.isfinite(duration) or duration <= 0:
        raise GeminiError("The measured video duration is required before Gemini analysis is queued.")
    row = AnalysisStage(
        asset_id=asset.id, file_sha256=digest, stage=STAGE, status="pending", remote_id="",
        model=model, content_key=key, result={"phase": "upload", "duration_seconds": duration}, safe_error="",
    )
    try:
        db.add(row)
        db.commit()
    except IntegrityError:
        db.rollback()
        found = _existing(db, asset.id, key)
        if found is None:
            raise
        return found
    return row


def authorize_read_again(db: Session, asset: Asset) -> None:
    """Authorize one explicit resubmission only after a recorded provider rejection."""
    path = storage.resolve(asset.file_path or "")
    if path is None:
        return
    digest = file_digest(path)
    stages = list(db.scalars(
        select(AnalysisStage).where(
            AnalysisStage.asset_id == asset.id,
            AnalysisStage.stage == STAGE,
            AnalysisStage.file_sha256 == digest,
        ).order_by(AnalysisStage.id.desc())
    ))
    if not stages:
        return
    stage = stages[0]
    result = dict(stage.result or {})
    if submission_uncertain(stage):
        raise GeminiError(UNCERTAIN_SUBMISSION_MESSAGE)
    if stage.status in {"pending", "running"}:
        raise GeminiError("A Gemini visual reading is already queued or running.")
    if stage.status != "failed" or result.get("interaction_id"):
        return
    has_submission_intent = bool(
        result.get("submission_attempts")
        or result.get("submission_started_at")
        or result.get("phase") == "submitting"
    )
    if not has_submission_intent:
        return
    if result.get("submission_state") != "rejected":
        raise GeminiError(UNCERTAIN_SUBMISSION_MESSAGE)
    result.update({
        "resubmission_authorized": True,
        "resubmission_authorized_at": utcnow().isoformat(timespec="seconds"),
        "resubmission_authorized_by": "read_again",
    })
    stage.result = result


def claim(stage_id: int, session_factory=SessionLocal) -> bool:
    """Take a pending stage. A second worker gets nothing."""
    with session_factory() as db:
        found = db.execute(
            update(AnalysisStage)
            .where(AnalysisStage.id == stage_id, AnalysisStage.status == "pending")
            .values(status="running", updated_at=utcnow())
            .returning(AnalysisStage.id)
        ).first()
        db.commit()
        return found is not None


def release_interrupted(db: Session) -> None:
    """Resume a stage unless its interaction submission outcome is unknowable."""
    rows = list(db.scalars(select(AnalysisStage).where(
        AnalysisStage.stage == STAGE, AnalysisStage.status == "running",
    )))
    for stage in rows:
        result = dict(stage.result or {})
        if _submission_uncertain_result(result):
            _mark_uncertain_stage(stage, result)
        else:
            stage.status = "pending"
            stage.updated_at = utcnow()
    db.commit()


def release_stale(db: Session, now=None, *, stale_after=None) -> int:
    """A stage left running by a dead worker can be polled again. A live step is left alone."""
    moment = now or utcnow()
    cutoff = moment - (stale_after or timedelta(minutes=10))
    rows = list(db.scalars(select(AnalysisStage).where(
        AnalysisStage.stage == STAGE,
        AnalysisStage.status == "running",
        AnalysisStage.updated_at < cutoff,
    )))
    released = 0
    for stage in rows:
        result = dict(stage.result or {})
        if _submission_uncertain_result(result):
            _mark_uncertain_stage(stage, result, moment=moment)
        else:
            stage.status = "pending"
            stage.updated_at = moment
            released += 1
    db.commit()
    return released


def advance(session_factory=SessionLocal, gateway=None, now=utcnow) -> int | None:
    """One upload, one status check, or one analysis. Returns the stage id, or None when idle."""
    with session_factory() as db:
        rows = db.scalars(
            select(AnalysisStage)
            .where(AnalysisStage.stage == STAGE, AnalysisStage.status == "pending")
            .order_by(AnalysisStage.updated_at, AnalysisStage.id)
        )
        stage_id = None
        for row in rows:
            speech = db.get(CreativeAnalysis, row.asset_id)
            speech_data = (speech.data or {}) if speech is not None else {}
            if not (str(speech_data.get("transcript") or "").strip()
                    or str(speech_data.get("transcript_note") or "").strip()):
                continue
            if _retry_due(row.result or {}, now()):
                stage_id = row.id
                break
    if stage_id is None:
        return None
    if not claim(stage_id, session_factory):
        return None
    try:
        _step(session_factory, stage_id, gateway, now)
    except Exception as exc:
        log.warning("Gemini stage %s stopped: %s", stage_id, type(exc).__name__)
        _settle_unexpected(session_factory, stage_id, exc, now=now)
    return stage_id


def _step(session_factory, stage_id: int, gateway, now) -> None:
    info = _load(session_factory, stage_id)
    if info is None:
        return
    if not info["speech_saved"]:
        with session_factory() as db:
            stage = db.get(AnalysisStage, stage_id)
            asset = db.get(Asset, stage.asset_id) if stage is not None else None
            if stage is not None:
                stage.status = "pending"
                stage.safe_error = "Whisper transcription is required before Gemini analysis."
            if asset is not None and asset.analysis_status in {"waiting", "hybrid"}:
                asset.analysis_status = "pending"
                asset.analysis_error = "Resuming speech transcription"
            db.commit()
        return
    if gateway is None:
        try:
            with session_factory() as db:
                gateway = SdkGateway(db)
        except gemini_api.GeminiConfigError as exc:
            _finish(session_factory, stage_id, status="failed", safe_error=str(exc), result=info["result"])
            return
    if _interaction_id(info):
        _poll_interaction(session_factory, stage_id, info, gateway, now)
        return
    if _submission_uncertain_result(info["result"]):
        _mark_uncertain(session_factory, stage_id, info)
        return
    if not _video_ready(info):
        _finish(session_factory, stage_id, status="failed", safe_error="The video file is missing.", result=info["result"])
        return
    if file_digest(info["path"]) != info["file_sha256"]:
        _fail_changed_video(session_factory, stage_id)
        return
    if _locally_expired(info, now):
        _requeue_upload(session_factory, stage_id, info)
        return
    if not info["remote_id"]:
        _upload(session_factory, stage_id, info, gateway, now)
    else:
        _poll(session_factory, stage_id, info, gateway, now)


def _upload(session_factory, stage_id: int, info: dict, gateway, now) -> None:
    label = display_name_for(info["file_sha256"])
    mime = mime_type_for(info["path"])
    try:
        found = gateway.find(label)
    except Exception as exc:
        _after_remote_error(
            session_factory, stage_id, info, exc, phase="upload", operation="files.list", now=now,
        )
        return
    if found is not None and _usable(found, now):
        _remember_file(session_factory, stage_id, info, found, now)
        return
    try:
        uploaded = gateway.upload(info["path"], label, mime)
    except Exception as exc:
        _after_remote_error(
            session_factory, stage_id, info, exc, phase="upload", operation="files.upload", now=now,
        )
        return
    if not uploaded.name or _remote_expired(uploaded, now) or _state_name(uploaded.state) == "FAILED":
        _finish(
            session_factory, stage_id, status="failed", remote_id=uploaded.name or "",
            safe_error="Gemini could not process the video file.",
            result=_merged(info, phase="upload"),
        )
        return
    _remember_file(session_factory, stage_id, info, uploaded, now)


def _poll(session_factory, stage_id: int, info: dict, gateway, now) -> None:
    try:
        remote = gateway.get(info["remote_id"])
    except Exception as exc:
        if gemini_api.is_missing_file(exc):
            info = _record_provider_error(
                info, exc, operation="files.get", request_stage="poll",
                attempt=_next_retry_attempt(info), may_have_been_accepted=False, manual=False,
            )
            _requeue_upload(session_factory, stage_id, info)
            return
        _after_remote_error(
            session_factory, stage_id, info, exc, phase="poll", operation="files.get", now=now,
        )
        return
    if _remote_expired(remote, now):
        _requeue_upload(session_factory, stage_id, info)
        return
    state = _state_name(remote.state)
    if state == "FAILED":
        _finish(
            session_factory, stage_id, status="failed", remote_id=info["remote_id"],
            safe_error="Gemini could not process the video file.",
            result=_merged(info, phase="poll", last_state=state, uri=remote.uri or info["result"].get("uri", "")),
        )
        return
    if state != "ACTIVE":
        _finish(
            session_factory, stage_id, status="pending", remote_id=info["remote_id"], safe_error="",
            result=_clear_retry(_merged(info, phase="poll", last_state=state or "PROCESSING", uri=remote.uri or info["result"].get("uri", ""))),
        )
        return
    if not remote.uri:
        _finish(
            session_factory, stage_id, status="failed", remote_id=info["remote_id"],
            safe_error="Gemini did not return a file address.",
            result=_merged(info, phase="poll", last_state=state),
        )
        return
    ready = _clear_retry(_merged(
        info, phase="interact", last_state="ACTIVE", uri=remote.uri,
        mime_type=remote.mime_type or info["result"].get("mime_type", ""),
    ))
    _submit_interaction(session_factory, stage_id, {**info, "result": ready, "remote_id": info["remote_id"]}, gateway)


def _submit_interaction(session_factory, stage_id: int, info: dict, gateway) -> None:
    """Journal submission intent before the non-idempotent create request."""
    model = info["model"] or gateway.model
    label = f"stage-{stage_id}"
    with session_factory() as db:
        stage = db.get(AnalysisStage, stage_id)
        if stage is None or stage.status != "running":
            return
        current = {**dict(stage.result or {}), **dict(info.get("result") or {})}
        if _submission_uncertain_result(current):
            _mark_uncertain_stage(stage, current)
            _release_waiting(db, stage.asset_id, "failed", UNCERTAIN_SUBMISSION_MESSAGE)
            db.commit()
            return
        has_prior_intent = bool(
            current.get("submission_attempts")
            or current.get("submission_started_at")
            or current.get("phase") == "submitting"
        )
        if has_prior_intent and not current.get("resubmission_authorized"):
            stage.status = "failed"
            stage.safe_error = SUBMISSION_RETRY_AUTH_MESSAGE
            stage.result = current
            stage.updated_at = utcnow()
            _release_waiting(db, stage.asset_id, "failed", SUBMISSION_RETRY_AUTH_MESSAGE)
            db.commit()
            return
        try:
            previous_attempts = max(int(current.get("submission_attempts") or 0), 0)
        except (TypeError, ValueError):
            previous_attempts = 0
        attempt = previous_attempts + 1
        submitting = _clear_retry({
            **current,
            "phase": "submitting",
            "submission_state": "submitting",
            "submission_attempts": attempt,
            "submission_label": label,
            "submission_started_at": utcnow().isoformat(timespec="seconds"),
        })
        submitting.pop("resubmission_authorized", None)
        submitting.pop("resubmission_authorized_at", None)
        submitting.pop("resubmission_authorized_by", None)
        stage.result = submitting
        stage.updated_at = utcnow()
        db.commit()
    info = {**info, "result": submitting}
    try:
        reply = gateway.analyse(
            model=model,
            uri=str(info["result"].get("uri") or ""),
            mime_type=str(info["result"].get("mime_type") or "video/mp4"),
            stage_label=label,
        )
    except Exception as exc:
        _record(session_factory, info, "failed", model=model)
        if _submission_outcome_unknown(exc):
            info = _record_provider_error(
                info, exc, operation="interactions.create", request_stage="interact",
                attempt=attempt, may_have_been_accepted=True, manual=True,
            )
            _mark_uncertain(session_factory, stage_id, info)
        else:
            _after_remote_error(
                session_factory, stage_id, info, exc, phase="interact", record=False,
                operation="interactions.create", attempt=attempt,
            )
        return
    if not reply.interaction_id:
        info = _append_diagnostic(info, {
            "provider": "gemini",
            "operation": "interactions.create",
            "http_status": None,
            "provider_error_code": None,
            "provider_message": "Gemini returned no interaction identifier.",
            "provider_details": None,
            "provider_body": None,
            "exception_class": "MissingInteractionId",
            "request_stage": "interact",
            "asset_id": int(info["asset_id"]),
            "attempt": attempt,
            "timestamp": utcnow().isoformat(timespec="seconds") + "Z",
            "request_may_have_been_accepted": True,
            "manual_investigation_required": True,
        })
        _mark_uncertain(session_factory, stage_id, info)
        return
    _finish(
        session_factory, stage_id, status="pending", remote_id=info["remote_id"], safe_error="",
        result=_merged(
            info, phase="interact", submission_state="accepted", submission_uncertain=False,
            manual_investigation_required=False,
            interaction_id=reply.interaction_id,
            interaction_status=reply.status or "in_progress",
        ),
    )


def _poll_interaction(session_factory, stage_id: int, info: dict, gateway, now) -> None:
    """One status read. A stored interaction is never submitted again."""
    model = info["model"] or getattr(gateway, "model", "")
    try:
        reply = gateway.fetch(_interaction_id(info))
    except Exception as exc:
        if _auth_window(exc):
            info = _record_provider_error(
                info, exc, operation="interactions.get", request_stage="interact",
                attempt=_next_retry_attempt(info), may_have_been_accepted=True, manual=False,
            )
            _finish(
                session_factory, stage_id, status="pending", remote_id=info["remote_id"],
                safe_error="Gemini did not respond in time.",
                result=_merged(info, phase="interact", last_error="Gemini did not respond in time."),
            )
            return
        _after_remote_error(session_factory, stage_id, info, exc, phase="interact", record=False,
                            operation="interactions.get", allow_interaction_read_retry=True, now=now)
        return
    status = (reply.status or "").casefold()
    if status in _OPEN_INTERACTION:
        _finish(
            session_factory, stage_id, status="pending", remote_id=info["remote_id"], safe_error="",
            result=_clear_retry(_merged(info, phase="interact", interaction_status=status)),
        )
        return
    if status != "completed":
        _record(session_factory, info, "failed", model=model, incoming=reply.input_tokens, outgoing=reply.output_tokens)
        _finish(
            session_factory, stage_id, status="failed", remote_id=info["remote_id"],
            safe_error=_interaction_failure(status),
            result=_merged(info, phase="interact", interaction_status=status or "failed"),
        )
        return
    try:
        evidence = parse_evidence(reply.text, float(info.get("duration_seconds") or 0))
    except GeminiError as exc:
        _record(session_factory, info, "failed", model=model, incoming=reply.input_tokens, outgoing=reply.output_tokens)
        _finish(
            session_factory, stage_id, status="failed", remote_id=info["remote_id"], safe_error=str(exc),
            result=_merged(info, phase="interact", interaction_status="completed"),
        )
        return
    _record(session_factory, info, "succeeded", model=model, incoming=reply.input_tokens, outgoing=reply.output_tokens)
    _finish(
        session_factory, stage_id, status="ready", remote_id=info["remote_id"], safe_error="",
        result=_merged(info, phase="done", last_error="", interaction_status="completed", **evidence),
    )


def _log_remote_failure(stage_id: int, info: dict, exc: BaseException) -> None:
    """Class name and status only. The message, body, and headers stay out of the log."""
    status_code = gemini_api.status_code_of(exc)
    log.warning(
        "asset=%s stage=%s error=%s status=%s",
        info.get("asset_id"),
        stage_id,
        type(exc).__name__,
        "-" if status_code is None else status_code,
    )


def _next_retry_attempt(info: dict) -> int:
    try:
        return max(int((info.get("result") or {}).get("retry_attempts") or 0), 0) + 1
    except (TypeError, ValueError):
        return 1


def _append_diagnostic(info: dict, diagnostic: dict) -> dict:
    result = dict(info.get("result") or {})
    history = list(result.get("provider_errors") or [])
    history.append(diagnostic)
    result["provider_errors"] = history[-10:]
    result["latest_provider_error"] = diagnostic
    result["manual_investigation_required"] = bool(
        result.get("manual_investigation_required")
        or diagnostic.get("manual_investigation_required")
    )
    return {**info, "result": result}


def _record_provider_error(
    info: dict,
    exc: BaseException,
    *,
    operation: str,
    request_stage: str,
    attempt: int,
    may_have_been_accepted: bool,
    manual: bool,
) -> dict:
    diagnostic = gemini_api.error_diagnostic(
        exc,
        operation=operation,
        request_stage=request_stage,
        asset_id=int(info.get("asset_id") or 0),
        attempt=attempt,
        request_may_have_been_accepted=may_have_been_accepted,
        manual_investigation_required=manual,
    )
    return _append_diagnostic(info, diagnostic)


def _retryable_service_error(exc: BaseException) -> bool:
    if gemini_api.is_retryable(exc):
        return True
    code = gemini_api.status_code_of(exc)
    return code == 429 and gemini_api.describe_failure(exc) != "Gemini quota is exhausted."


def _retryable_interaction_read(exc: BaseException) -> bool:
    if gemini_api.is_timeout(exc) or gemini_api.is_network(exc):
        return True
    code = gemini_api.status_code_of(exc)
    if code == 429:
        return gemini_api.describe_failure(exc) != "Gemini quota is exhausted."
    return bool(code is not None and code >= 500)


def _retry_after_seconds(exc: BaseException, moment: datetime) -> int | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or getattr(exc, "headers", None)
    if headers is None:
        return None
    milliseconds = headers.get("retry-after-ms")
    if milliseconds is not None:
        try:
            seconds = math.ceil(float(str(milliseconds).strip()) / 1000)
        except (TypeError, ValueError, OverflowError):
            seconds = 0
    else:
        value = str(headers.get("retry-after") or "").strip()
        try:
            seconds = math.ceil(float(value))
        except (TypeError, ValueError, OverflowError):
            try:
                target = parsedate_to_datetime(value)
                target = _naive(target)
                seconds = math.ceil((target - _naive(moment)).total_seconds()) if target else 0
            except (TypeError, ValueError, OverflowError):
                seconds = 0
    if seconds < 1:
        return None
    return min(seconds, RETRY_AFTER_MAX_SECONDS)


def _schedule_retry(session_factory, stage_id: int, info: dict, exc: BaseException, *, phase: str,
                    message: str, now=utcnow) -> None:
    result = dict(info.get("result") or {})
    attempt = int(result.get("retry_attempts") or 0) + 1
    if attempt >= MAX_ATTEMPTS:
        _finish(
            session_factory, stage_id, status="failed", remote_id=info.get("remote_id"),
            safe_error=f"{message} Automatic retry stopped after {MAX_ATTEMPTS} attempts.",
            result=_clear_retry(_merged(info, phase=phase, retry_attempts=attempt, last_error=message)),
        )
        return
    moment = _naive(now())
    backoff = min(RETRY_BASE_SECONDS * (2 ** (attempt - 1)), RETRY_MAX_SECONDS)
    retry_after = _retry_after_seconds(exc, moment)
    delay = min(max(backoff, retry_after or 0), RETRY_AFTER_MAX_SECONDS)
    retry_at = (moment + timedelta(seconds=delay)).isoformat(timespec="seconds")
    _finish(
        session_factory, stage_id, status="pending", remote_id=info.get("remote_id"),
        safe_error=f"{message} Attempt {attempt} of {MAX_ATTEMPTS}; retry scheduled for {retry_at} UTC.",
        result=_merged(info, phase=phase, retry_attempts=attempt, retry_at=retry_at, last_error=message),
    )


def _retry_due(result: dict, moment: datetime) -> bool:
    retry_at = _parse_time(result.get("retry_at"))
    if retry_at is None:
        return True
    return _naive(retry_at) <= _naive(moment)


def _clear_retry(result: dict) -> dict:
    cleaned = dict(result)
    cleaned.pop("retry_at", None)
    cleaned.pop("retry_attempts", None)
    return cleaned


def _mark_uncertain_stage(stage: AnalysisStage, result: dict, *, moment=None) -> None:
    stage.status = "failed"
    stage.safe_error = UNCERTAIN_SUBMISSION_MESSAGE
    stage.result = {
        **result,
        "phase": "submission_uncertain",
        "submission_state": "uncertain",
        "submission_uncertain": True,
        "manual_investigation_required": True,
    }
    stage.updated_at = moment or utcnow()


def _submission_uncertain_result(result: dict) -> bool:
    if result.get("interaction_id"):
        return False
    state = result.get("submission_state")
    try:
        attempts = int(result.get("submission_attempts") or 0)
    except (TypeError, ValueError):
        attempts = 0
    return bool(
        result.get("submission_uncertain")
        or result.get("phase") == "submitting"
        or state in {"submitting", "uncertain", "accepted"}
        or state == "not_sent"
        or (attempts > 0 and state not in {"rejected", "confirmed_absent"})
        or (
            result.get("submission_started_at")
            and state not in {"rejected", "confirmed_absent"}
        )
    )


def submission_uncertain(stage: AnalysisStage) -> bool:
    return _submission_uncertain_result(dict(stage.result or {}))


def resolve_uncertain_submission(stage_id: int, *, session_factory=SessionLocal,
                                 interaction_id: str | None = None,
                                 provider_confirmed_absent: bool = False) -> bool:
    """Resume only after an operator finds the interaction or confirms it is absent.

    The SDK cannot list interactions. Supplying an ID resumes polling; confirming
    absence explicitly permits one new submission. This helper is intentionally
    not called by automatic restart or retry logic.
    """
    if bool(interaction_id) == bool(provider_confirmed_absent):
        raise ValueError("Provide a found interaction ID or explicitly confirm absence, but not both.")
    with session_factory() as db:
        stage = db.get(AnalysisStage, stage_id)
        if stage is None or not submission_uncertain(stage):
            return False
        result = dict(stage.result or {})
        result.pop("submission_uncertain", None)
        result.pop("retry_at", None)
        result.pop("retry_attempts", None)
        result["phase"] = "interact"
        if interaction_id:
            result["interaction_id"] = interaction_id
            result["interaction_status"] = "in_progress"
            result["submission_state"] = "accepted"
            result["submission_uncertain"] = False
        else:
            result.pop("interaction_id", None)
            result["interaction_status"] = ""
            result["submission_state"] = "confirmed_absent"
            result["resubmission_authorized"] = True
            result["resubmission_authorized_at"] = utcnow().isoformat(timespec="seconds")
            result["resubmission_authorized_by"] = "operator_confirmed_absent"
            result["submission_uncertain"] = False
        result["manual_investigation_required"] = False
        stage.status = "pending"
        stage.safe_error = ""
        stage.result = result
        stage.updated_at = utcnow()
        db.commit()
        return True


def _mark_uncertain(session_factory, stage_id: int, info: dict) -> None:
    with session_factory() as db:
        stage = db.get(AnalysisStage, stage_id)
        if stage is None:
            return
        current = {**dict(stage.result or {}), **dict(info.get("result") or {})}
        _mark_uncertain_stage(stage, current)
        _release_waiting(db, stage.asset_id, "failed", UNCERTAIN_SUBMISSION_MESSAGE)
        db.commit()


def _submission_outcome_unknown(exc: BaseException) -> bool:
    return not (_submission_definitely_not_sent(exc) or _submission_rejected(exc))


def _after_remote_error(session_factory, stage_id: int, info: dict, exc: BaseException, *, phase: str,
                        operation: str | None = None, attempt: int | None = None,
                        record: bool = True, allow_interaction_read_retry: bool = False, now=utcnow) -> None:
    _log_remote_failure(stage_id, info, exc)
    operation = operation or {
        "upload": "files.operation",
        "poll": "files.get",
        "interact": "interactions.get" if _interaction_id(info) else "interactions.create",
    }.get(phase, phase)
    request_may_be_accepted = bool(
        operation == "interactions.create" and _submission_outcome_unknown(exc)
        or operation == "interactions.get" and _interaction_id(info)
        or operation == "files.upload" and _submission_outcome_unknown(exc)
    )
    manual = operation == "interactions.create" and request_may_be_accepted
    info = _record_provider_error(
        info,
        exc,
        operation=operation,
        request_stage=phase,
        attempt=attempt or _next_retry_attempt(info),
        may_have_been_accepted=request_may_be_accepted,
        manual=manual,
    )
    message = gemini_api.describe_failure(exc)
    retryable = (
        _retryable_interaction_read(exc) if allow_interaction_read_retry
        else phase in {"upload", "poll"} and _retryable_service_error(exc)
    )
    if operation == "interactions.create" and _submission_rejected(exc):
        info["result"]["submission_state"] = "rejected"
        info["result"]["submission_rejected_status"] = gemini_api.status_code_of(exc)
        info["result"]["submission_rejected_at"] = utcnow().isoformat(timespec="seconds")
        info["result"]["manual_investigation_required"] = False
    if record and not retryable:
        _record(session_factory, info, "failed")
    if retryable:
        _schedule_retry(session_factory, stage_id, info, exc, phase=phase, message=message, now=now)
        return
    _finish(
        session_factory, stage_id,
        status="failed",
        remote_id=info["remote_id"],
        safe_error=message,
        result=_clear_retry(_merged(info, phase=phase, last_error=message)),
    )


def _submission_rejected(exc: BaseException) -> bool:
    response = getattr(exc, "response", None)
    if response is None:
        if not isinstance(exc, genai_errors.ClientError):
            return False
        code = gemini_api.status_code_of(exc)
    else:
        code = getattr(response, "status_code", None)
    return bool(isinstance(code, int) and 400 <= code < 500 and code != 408)


def _submission_definitely_not_sent(exc: BaseException) -> bool:
    # The SDK create call may raise these after dispatch; this path has no
    # exception type that proves the request never reached the provider.
    return False


def _remember_file(session_factory, stage_id: int, info: dict, remote: RemoteFile, now) -> None:
    created = _naive(remote.create_time)
    uploaded = created or now()
    expires = _naive(remote.expiration_time)
    if expires is None and created is not None:
        expires = created + FILE_TTL
    _finish(
        session_factory, stage_id, status="pending", remote_id=remote.name, safe_error="",
        result=_clear_retry(_merged(
            info, phase="poll", uri=remote.uri, mime_type=remote.mime_type or mime_type_for(info["path"]),
            uploaded_at=uploaded.isoformat(timespec="seconds"),
            expires_at=expires.isoformat(timespec="seconds") if expires else "",
            last_state=_state_name(remote.state) or "PROCESSING",
        )),
    )


def _requeue_upload(session_factory, stage_id: int, info: dict) -> None:
    """The remote file is gone or older than its 48-hour life. The next tick may upload once."""
    _finish(
        session_factory, stage_id, status="pending", remote_id="", safe_error="The Gemini file expired.",
        result=_merged(
            info, phase="upload", uri="", expires_at="", uploaded_at="", last_state="", interaction_id="",
        ),
    )


def _settle_unexpected(session_factory, stage_id: int, exc: BaseException, *, now=utcnow) -> None:
    info = _load(session_factory, stage_id) or {"remote_id": "", "result": {}, "model": "", "asset_id": None}
    if info.get("result", {}).get("phase") == "done":
        return
    if _submission_uncertain_result(info.get("result") or {}):
        _mark_uncertain(session_factory, stage_id, info)
        return
    message = str(exc) if isinstance(exc, (GeminiError, gemini_api.GeminiConfigError)) else gemini_api.describe_failure(exc)
    if gemini_api.is_retryable(exc):
        _schedule_retry(session_factory, stage_id, info, exc, phase=str(info.get("result", {}).get("phase") or "upload"),
                        message=message, now=now)
        return
    _finish(
        session_factory, stage_id, status="failed", remote_id=str(info.get("remote_id") or ""),
        safe_error=message, result=dict(info.get("result") or {}),
    )


def _release_waiting(db: Session, asset_id: int, status: str, safe_error: str) -> None:
    """A Read again waits here. Ready evidence may then be read; a failure keeps the old report."""
    if status not in {"ready", "failed"}:
        return
    asset = db.get(Asset, asset_id)
    if asset is None or asset.analysis_status != "waiting":
        return
    if status == "ready":
        record = db.get(CreativeAnalysis, asset_id)
        data = (record.data or {}) if record is not None else {}
        speech_saved = bool(
            str(data.get("transcript") or "").strip()
            or str(data.get("transcript_note") or "").strip()
        )
        # The worker's pending path transcribes first and reuses this SHA-matched stage.
        asset.analysis_status = "hybrid" if speech_saved else "pending"
        asset.analysis_error = "" if speech_saved else "Resuming speech transcription"
    else:
        asset.analysis_status = "failed"
        asset.analysis_error = safe_error or "Visual evidence could not be read."


def _note_progress(db: Session, asset_id: int, status: str, result: dict) -> None:
    """Tell a waiting asset which Gemini step is underway. This does not start a new call."""
    if status != "pending":
        return
    asset = db.get(Asset, asset_id)
    if asset is None or asset.analysis_status != "waiting":
        return
    phase = str((result or {}).get("phase") or "")
    if phase == "interact" and (result or {}).get("interaction_id"):
        asset.analysis_error = "Gemini is reading the visuals."
    elif phase == "poll":
        asset.analysis_error = "Gemini is processing the video."
    elif phase == "upload":
        asset.analysis_error = "Uploading the video to Gemini."
    else:
        asset.analysis_error = "Waiting for visual evidence."


def _finish(session_factory, stage_id: int, *, status: str, result: dict, remote_id: str | None = None, safe_error: str = "") -> None:
    with session_factory() as db:
        stage = db.get(AnalysisStage, stage_id)
        if stage is None:
            return
        stage.status = status
        stage.result = result
        stage.safe_error = safe_error
        if remote_id is not None:
            stage.remote_id = remote_id
        stage.updated_at = utcnow()
        _release_waiting(db, stage.asset_id, status, safe_error)
        _note_progress(db, stage.asset_id, status, result)
        db.commit()


def _fail_changed_video(session_factory, stage_id: int) -> None:
    message = "The video changed after Gemini was queued. Analysis is being resumed for the current file."
    with session_factory() as db:
        stage = db.get(AnalysisStage, stage_id)
        if stage is None:
            return
        stage.status = "failed"
        stage.safe_error = message
        stage.updated_at = utcnow()
        asset = db.get(Asset, stage.asset_id)
        if asset is not None and asset.analysis_status in {"waiting", "hybrid"}:
            asset.analysis_status = "pending"
            asset.analysis_error = message
        db.commit()


def _record(session_factory, info: dict, status: str, *, model: str = "", incoming: int | None = None, outgoing: int | None = None) -> None:
    with session_factory() as db:
        gemini_api.record_usage(
            db,
            request_id=f"gemini-{info['asset_id']}-{uuid.uuid4().hex}",
            status=status,
            model=model or info.get("model") or gemini_api.DEFAULT_MODEL,
            asset_id=info.get("asset_id"),
            input_tokens=incoming,
            output_tokens=outgoing,
        )
        db.commit()


def _load(session_factory, stage_id: int) -> dict | None:
    with session_factory() as db:
        stage = db.get(AnalysisStage, stage_id)
        if stage is None:
            return None
        asset = db.get(Asset, stage.asset_id)
        speech_record = db.get(CreativeAnalysis, stage.asset_id)
        path = storage.resolve(asset.file_path) if asset is not None else None
        result = dict(stage.result or {})
        speech_data = (speech_record.data or {}) if speech_record is not None else {}
        speech_saved = bool(
            str(speech_data.get("transcript") or "").strip()
            or str(speech_data.get("transcript_note") or "").strip()
        )
        return {
            "stage_id": stage.id,
            "asset_id": stage.asset_id,
            "file_sha256": stage.file_sha256,
            "remote_id": stage.remote_id or "",
            "model": stage.model or "",
            "result": result,
            "duration_seconds": result.get("duration_seconds") or speech_data.get("duration_seconds"),
            "speech_saved": speech_saved,
            "path": path,
            "kind": asset.kind if asset is not None else "",
            "preview_only": bool(asset.preview_only) if asset is not None else False,
        }


def _existing(db: Session, asset_id: int, key: str) -> AnalysisStage | None:
    return db.scalar(
        select(AnalysisStage).where(
            AnalysisStage.asset_id == asset_id,
            AnalysisStage.stage == STAGE,
            AnalysisStage.content_key == key,
        )
    )


def _video_ready(info: dict) -> bool:
    path = info["path"]
    return (
        path is not None
        and info["kind"] == "video"
        and not info["preview_only"]
        and path.suffix.lower() in storage.VIDEO_EXTENSIONS
        and path.is_file()
    )


def _locally_expired(info: dict, now) -> bool:
    if not info["remote_id"]:
        return False
    moment = now()
    uploaded = _parse_time(info["result"].get("uploaded_at"))
    if uploaded is not None and moment - uploaded >= FILE_TTL:
        return True
    expires = _parse_time(info["result"].get("expires_at"))
    return expires is not None and expires <= moment


def _usable(remote: RemoteFile, now) -> bool:
    return bool(remote.name) and _state_name(remote.state) != "FAILED" and not _remote_expired(remote, now)


def _remote_expired(remote: RemoteFile, now) -> bool:
    expires = _naive(remote.expiration_time)
    return expires is not None and expires <= now()


def _merged(info: dict, **updates) -> dict:
    data = dict(info["result"])
    data.update(updates)
    return data


def _text(value: str, fallback: str) -> str:
    cleaned = " ".join(value.split())
    return cleaned or fallback


def _parse_time(value) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _naive(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is not None:
        from datetime import timezone
        return value.astimezone(timezone.utc).replace(tzinfo=None)
    return value


def _state_name(value) -> str:
    if value is None:
        return ""
    name = getattr(value, "name", None) or getattr(value, "value", None) or value
    return str(name).split(".")[-1].upper()


def _as_remote(item) -> RemoteFile:
    return RemoteFile(
        name=str(getattr(item, "name", "") or ""),
        uri=str(getattr(item, "uri", "") or ""),
        state=_state_name(getattr(item, "state", None)),
        display_name=str(getattr(item, "display_name", "") or ""),
        mime_type=str(getattr(item, "mime_type", "") or ""),
        expiration_time=getattr(item, "expiration_time", None),
        create_time=getattr(item, "create_time", None),
    )


def _reply_from_interaction(interaction) -> ModelReply:
    usage = getattr(interaction, "usage", None)
    incoming, outgoing = _token_counts(usage)
    return ModelReply(
        text=getattr(interaction, "output_text", None) or "",
        input_tokens=incoming,
        output_tokens=outgoing,
        interaction_id=str(getattr(interaction, "id", "") or ""),
        status=str(getattr(interaction, "status", "") or ""),
    )


def _interaction_id(info: dict) -> str:
    return str(info["result"].get("interaction_id") or "")


def _auth_window(exc: BaseException) -> bool:
    """A long background read can surface as 401 when its auth window lapses. The next get checks status."""
    return getattr(exc, "code", None) == 401 or getattr(exc, "status", None) == "UNAUTHENTICATED"


def _interaction_failure(status: str) -> str:
    if status == "cancelled":
        return "Gemini cancelled the video reading."
    if status == "budget_exceeded":
        return "Gemini quota is exhausted."
    return "Gemini could not complete the video reading."


_OPEN_INTERACTION = {"in_progress", "queued", "requires_action", "requires_continuation", "idle"}


def _token_counts(usage) -> tuple[int | None, int | None]:
    """Input tokens, plus output and thinking tokens together. Missing fields stay empty."""
    if usage is None:
        return None, None
    incoming = getattr(usage, "total_input_tokens", None)
    outgoing = getattr(usage, "total_output_tokens", None)
    thoughts = getattr(usage, "total_thought_tokens", None)
    if outgoing is None and thoughts is None:
        return incoming, None
    return incoming, (outgoing or 0) + (thoughts or 0)
