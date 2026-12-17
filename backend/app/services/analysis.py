"""Read a video creative: local speech, TwelveLabs observations, then one Groq reading.

A newly uploaded full video is transcribed and queued for TwelveLabs. Groq is not
called until those observations match the file, and it is not sent the video.
A failed reading leaves a report that was already saved.
"""

import logging
import random
import re
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from ..db import SessionLocal
from ..models import AnalysisStage, Asset, CreativeAnalysis, utcnow
from . import config_store, hybrid_analysis, storage, twelvelabs_video, video, video_analysis

log = logging.getLogger(__name__)


class AnalysisError(RuntimeError):
    pass


def analyse_video(path: Path, whisper_model: str = "small", transcribe=video.transcribe) -> dict:
    duration, has_audio = video.probe(path)
    transcript, note = {"language": "", "text": ""}, "This video has no audio track."
    if has_audio:
        with tempfile.TemporaryDirectory(prefix="metabot-video-") as folder:
            try:
                transcript = transcribe(video.extract_audio(path, Path(folder)), whisper_model)
            except Exception as exc:
                log.warning("Transcription failed: %s", exc)
                raise AnalysisError("Speech could not be transcribed.") from exc
        note = "" if transcript["text"] else "No speech was detected."
    result = {"kind": "video", "duration_seconds": round(duration, 3), "transcript": transcript["text"][:6000],
              "transcript_note": note, "language": transcript["language"]}
    segments = _speech_segments(transcript.get("segments"))
    if segments:
        result["transcript_segments"] = segments
    if result["transcript"]:
        result["transcript_uncertainty"] = (
            "Whisper segment times are stored with the wording. "
            "The transcript was not independently verified and is not a perfect record."
        )
    return result


def _speech_segments(raw) -> list[dict]:
    """Keep Whisper's start times. No confidence score is invented."""
    if not isinstance(raw, list):
        return []
    segments = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        try:
            start = round(float(item.get("start")), 1)
        except (TypeError, ValueError):
            continue
        segments.append({"start": start, "text": text})
    return segments


# --- queue (processed by the single worker) -----------------------------------

def reset_interrupted(db: Session) -> None:
    """Resume a crashed reading without changing its provider stage."""
    ids = list(db.scalars(select(Asset.id).where(Asset.analysis_status == "analysing")))
    for asset_id in ids:
        status = "hybrid" if _evidence_ready(SessionLocal, asset_id) else "pending"
        db.execute(
            update(Asset)
            .where(Asset.id == asset_id, Asset.analysis_status == "analysing")
            .values(analysis_status=status)
        )
    db.commit()


def request(db: Session, asset: Asset) -> None:
    """Queue a fresh reading. Full videos always enter the Whisper queue first."""
    if asset.analysis_status in {"pending", "waiting", "hybrid", "analysing"}:
        return
    if _full_video(asset):
        try:
            twelvelabs_video.authorize_read_again(db, asset)
        except twelvelabs_video.TwelveLabsError as exc:
            db.rollback()
            raise AnalysisError(str(exc)) from None
        asset.analysis_status, asset.analysis_error = "pending", "Queued for speech transcription"
        db.commit()
        return
    asset.analysis_status, asset.analysis_error = "pending", ""
    db.commit()


def _full_video(asset: Asset) -> bool:
    path = storage.resolve(asset.file_path or "")
    return (
        asset.kind == "video"
        and not asset.preview_only
        and path is not None
        and path.suffix.lower() in storage.VIDEO_EXTENSIONS
    )


def _prepare_twelvelabs(db: Session, asset: Asset, duration_seconds: float | None = None) -> str:
    """Reuse this file's TwelveLabs stage, or queue one. Missing configuration blocks reporting."""
    path = storage.resolve(asset.file_path or "")
    if path is None:
        return "unavailable"
    digest = twelvelabs_video.file_digest(path)
    stages = list(db.scalars(
        select(AnalysisStage).where(
            AnalysisStage.asset_id == asset.id,
            AnalysisStage.stage == twelvelabs_video.STAGE,
            AnalysisStage.file_sha256 == digest,
        ).order_by(AnalysisStage.id.desc())
    ))
    ready = next((item for item in stages if item.status == "ready"), None)
    if ready is not None:
        return "ready"
    stage = stages[0] if stages else None
    if stage is not None and twelvelabs_video.submission_uncertain(stage):
        return "uncertain"
    if stage is None:
        if not config_store.get(db, "twelvelabs_api_key"):
            return "unconfigured"
        try:
            stage = twelvelabs_video.queue(
                db, asset, duration_seconds=float(duration_seconds or 0),
            )
        except twelvelabs_video.TwelveLabsConfigError:
            return "unconfigured"
        except twelvelabs_video.TwelveLabsError as exc:
            raise AnalysisError(str(exc)) from None
    elif stage.status == "failed":
        return "retry_authorization_required"
    if stage.status == "ready":
        return "ready"
    return "waiting"


def _stored_speech(session_factory, asset_id: int, path: Path | None = None) -> dict | None:
    """Reuse only a transcript fingerprinted to this exact video file."""
    with session_factory() as db:
        record = db.get(CreativeAnalysis, asset_id)
    data = (record.data if record else None) or {}
    if path is not None:
        try:
            current_sha256 = twelvelabs_video.file_digest(path)
        except OSError:
            return None
        if data.get("transcript_sha256") != current_sha256:
            return None
    transcript = str(data.get("transcript") or "").strip()
    note = str(data.get("transcript_note") or "").strip()
    if not transcript and not note:
        return None
    try:
        duration = float(data.get("duration_seconds") or 0)
    except (TypeError, ValueError):
        duration = 0.0
    stored = {
        "kind": "video",
        "duration_seconds": duration,
        "transcript": transcript[:6000],
        "transcript_note": str(data.get("transcript_note") or ""),
        "language": str(data.get("language") or ""),
    }
    segments = data.get("transcript_segments")
    if isinstance(segments, list) and segments:
        stored["transcript_segments"] = segments
    uncertainty = str(data.get("transcript_uncertainty") or "").strip()
    if uncertainty:
        stored["transcript_uncertainty"] = uncertainty
    return stored


def _evidence_ready(session_factory, asset_id: int) -> bool:
    """Ready visual observations for this file, plus the stored transcript. No provider calls."""
    with session_factory() as db:
        asset = db.get(Asset, asset_id)
        path = storage.resolve(asset.file_path or "") if asset else None
    if path is None:
        return False
    spoken = _stored_speech(session_factory, asset_id, path)
    if spoken is None:
        return False
    return hybrid_analysis.load_evidence(
        session_factory, asset_id, path, spoken, require_transcript=bool(spoken["transcript"]),
    ) is not None


def reconcile_waiting(session_factory=SessionLocal) -> list[int]:
    """Resume missing speech work, or promote assets with both inputs ready.

    Older versions could queue visual analysis before Whisper. A waiting asset without
    stored speech returns to pending so the worker can transcribe it. Ready
    evidence is retained and reused by the normal full-video path.
    """
    with session_factory() as db:
        ids = list(db.scalars(select(Asset.id).where(Asset.analysis_status == "waiting").order_by(Asset.id)))
    promoted = []
    for asset_id in ids:
        with session_factory() as db:
            asset = db.get(Asset, asset_id)
            path = storage.resolve(asset.file_path or "") if asset else None
        if path is None or _stored_speech(session_factory, asset_id, path) is None:
            with session_factory() as db:
                found = db.execute(
                    update(Asset)
                    .where(Asset.id == asset_id, Asset.analysis_status == "waiting")
                    .values(analysis_status="pending", analysis_error="Resuming speech transcription")
                    .returning(Asset.id)
                ).first()
                db.commit()
            continue
        if not _evidence_ready(session_factory, asset_id):
            continue
        with session_factory() as db:
            found = db.execute(
                update(Asset)
                .where(Asset.id == asset_id, Asset.analysis_status == "waiting")
                .values(analysis_status="hybrid", analysis_error="")
                .returning(Asset.id)
            ).first()
            db.commit()
        if found is not None:
            promoted.append(asset_id)
    return promoted


_ATTEMPT = re.compile(r"Attempt (\d+) of 3")
_NEXT_TRY = re.compile(r"Next try at (\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)")
_RETRY_LIMIT = 3


def _attempt(text: str) -> int:
    match = _ATTEMPT.search(text or "")
    if match is None:
        return 0
    try:
        return int(match.group(1))
    except ValueError:
        return 0


def _retry_message(previous: str, delay: int, reason: str) -> tuple[str, str]:
    """A temporary Groq failure waits. Quota and bad requests never reach this."""
    attempt = _attempt(previous) + 1
    if attempt >= _RETRY_LIMIT:
        return "failed", f"{reason} Automatic retry has stopped after 3 attempts."
    wait = min(max(int(delay), 1) * (2 ** (attempt - 1)), 15 * 60)
    wait += random.randint(0, 5)
    when = (utcnow() + timedelta(seconds=wait)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return "retry", (
        f"{reason} Waiting for the Groq limit to reset. Attempt {attempt} of 3. Next try at {when}"
    )


def release_due_retries(session_factory=SessionLocal, now=None) -> list[int]:
    """Move a scheduled retry back onto its queue once the wait has passed."""
    moment = now or utcnow()
    with session_factory() as db:
        rows = list(db.scalars(select(Asset).where(Asset.analysis_status == "retry")))
        due = []
        for asset in rows:
            match = _NEXT_TRY.search(asset.analysis_error or "")
            if match is None:
                due.append((asset.id, asset.analysis_error or ""))
                continue
            try:
                scheduled = datetime_from_stamp(match.group(1))
            except ValueError:
                due.append((asset.id, asset.analysis_error or ""))
                continue
            if scheduled <= moment:
                due.append((asset.id, asset.analysis_error or ""))
    promoted = []
    for asset_id, previous in due:
        target = "hybrid" if _evidence_ready(session_factory, asset_id) else "pending"
        with session_factory() as db:
            found = db.execute(
                update(Asset)
                .where(Asset.id == asset_id, Asset.analysis_status == "retry")
                .values(analysis_status=target, analysis_error=previous)
                .returning(Asset.id)
            ).first()
            db.commit()
        if found is not None:
            promoted.append(asset_id)
    return promoted


def datetime_from_stamp(text: str):
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ")


def _claim_next(db: Session):
    """One pending or hybrid asset. A second worker gets nothing for that same row."""
    while True:
        asset_id = db.scalar(
            select(Asset.id)
            .where(Asset.analysis_status.in_(("pending", "hybrid")))
            .order_by(Asset.id)
            .limit(1)
        )
        if asset_id is None:
            return None
        previous = db.scalar(select(Asset.analysis_error).where(Asset.id == asset_id)) or ""
        current = db.scalar(select(Asset.analysis_status).where(Asset.id == asset_id))
        note = "Generating the report." if current == "hybrid" else "Transcribing speech"
        attempt = _attempt(previous)
        if attempt:
            note = f"{note} Attempt {attempt} of 3."
        found = db.execute(
            update(Asset)
            .where(Asset.id == asset_id, Asset.analysis_status.in_(("pending", "hybrid")))
            .values(analysis_status="analysing", analysis_error=note)
            .returning(Asset.id)
        ).first()
        db.commit()
        if found is None:
            continue
        asset = db.get(Asset, asset_id)
        return asset, previous


def _thumbnail_report(session_factory, asset_id: int) -> tuple[dict | None, str]:
    """A downloaded thumbnail is not a video. Keep a finished video report if one already exists."""
    with session_factory() as db:
        record = db.get(CreativeAnalysis, asset_id)
        data = record.data if record else None
    if data and data.get("content_key") and not data.get("preview_only"):
        return None, ""
    return video_analysis.preview_report(), "preview only"


def _finished_report(data: dict | None) -> bool:
    return bool(str((data or {}).get("summary") or "").strip())


def _remember_speech(session_factory, asset_id: int, spoken: dict, file_sha256: str) -> None:
    """Persist speech alongside any existing report without replacing its fields."""
    with session_factory() as db:
        record = db.get(CreativeAnalysis, asset_id)
        speech = {
            "kind": "video",
            "duration_seconds": spoken["duration_seconds"],
            "transcript": spoken["transcript"],
            "transcript_note": spoken["transcript_note"],
            "language": spoken["language"],
            "transcript_sha256": file_sha256,
        }
        if spoken.get("transcript_segments"):
            speech["transcript_segments"] = spoken["transcript_segments"]
        if str(spoken.get("transcript_uncertainty") or "").strip():
            speech["transcript_uncertainty"] = spoken["transcript_uncertainty"]
        if record is None:
            db.add(CreativeAnalysis(asset_id=asset_id, model="whisper", data=speech))
        else:
            data = dict(record.data or {})
            data.update(speech)
            record.data = data
        db.commit()


def _waiting_note(session_factory, asset_id: int) -> str:
    with session_factory() as db:
        stage = db.scalar(
            select(AnalysisStage).where(
                AnalysisStage.asset_id == asset_id,
                AnalysisStage.stage == twelvelabs_video.STAGE,
            ).order_by(AnalysisStage.id.desc()).limit(1)
        )
    result = (stage.result if stage else None) or {}
    phase = str(result.get("phase") or "")
    if phase == "analysis_poll" and stage and stage.remote_id:
        return "TwelveLabs is analyzing the video."
    if phase == "asset_poll":
        return "TwelveLabs is processing the uploaded video."
    if phase == "asset_upload":
        return "Uploading the video to TwelveLabs."
    return "Waiting for visual evidence."


def _read_full_video(session_factory, asset_id: int, path: Path, whisper_model: str,
                     transcribe, complete) -> tuple[dict | None, str, str, str]:
    """Transcribe, queue TwelveLabs, and call Groq only when observations are ready."""
    digest = twelvelabs_video.file_digest(path)
    spoken = _stored_speech(session_factory, asset_id, path)
    if spoken is None:
        spoken = analyse_video(path, whisper_model, transcribe)
        if twelvelabs_video.file_digest(path) != digest:
            raise AnalysisError("The video changed during transcription. Analysis stopped to avoid mixing evidence.")
    _remember_speech(session_factory, asset_id, spoken, digest)
    evidence = hybrid_analysis.load_evidence(
        session_factory, asset_id, path, spoken, require_transcript=bool(spoken["transcript"]),
    )
    if evidence is None:
        with session_factory() as db:
            asset = db.get(Asset, asset_id)
            outcome = (
                _prepare_twelvelabs(db, asset, float(spoken["duration_seconds"]))
                if asset is not None else "unavailable"
            )
        evidence = hybrid_analysis.load_evidence(
            session_factory, asset_id, path, spoken, require_transcript=bool(spoken["transcript"]),
        )
        if evidence is None:
            if outcome == "unconfigured":
                raise AnalysisError("TwelveLabs is not configured. Visual analysis cannot continue.")
            if outcome == "ready":
                raise AnalysisError("Saved TwelveLabs observations are invalid for this video.")
            if outcome == "uncertain":
                raise AnalysisError(twelvelabs_video.UNCERTAIN_SUBMISSION_MESSAGE)
            if outcome == "retry_authorization_required":
                raise AnalysisError(twelvelabs_video.SUBMISSION_RETRY_AUTH_MESSAGE)
            return None, "", "waiting", _waiting_note(session_factory, asset_id)
    result, name = hybrid_analysis.review(
        path, spoken, evidence, asset_id=asset_id, session_factory=session_factory, complete=complete,
    )
    return result, name, "done", ""


def process_next(session_factory=SessionLocal, transcribe=video.transcribe, complete=None) -> int | None:
    """Read one creative. A full video waits for TwelveLabs. The worker calls this."""
    return _process(session_factory, transcribe, complete)


def _process(session_factory, transcribe, complete) -> int | None:
    with session_factory() as db:
        claimed = _claim_next(db)
        if claimed is None:
            return None
        asset, prior_error = claimed
        asset_id, kind, preview_only = asset.id, asset.kind, bool(asset.preview_only)
        path = storage.resolve(asset.file_path)
        whisper_model = config_store.get(db, "whisper_model")

    result, error, status, name = None, "", "done", ""
    retry_after = None
    try:
        if path is None:
            raise AnalysisError("The file is missing.")
        if kind == "video" and preview_only:
            result, name = _thumbnail_report(session_factory, asset_id)
        elif kind == "video" and path.suffix.lower() in storage.VIDEO_EXTENSIONS:
            result, name, status, error = _read_full_video(
                session_factory, asset_id, path, whisper_model, transcribe, complete,
            )
        else:
            status, error = "none", "Images are not read: only speech in videos is."
    except (AnalysisError, video.VideoError, video_analysis.ReportError) as exc:
        status, error = "failed", str(exc)
        delay = getattr(exc, "retry_after", None)
        if isinstance(delay, int) and delay > 0:
            retry_after = delay
    except Exception as exc:  # the item must not stay "analysing"
        log.exception("Reading asset %s failed", asset_id)
        status, error = "failed", f"Unexpected error ({type(exc).__name__}). See the worker log."

    with session_factory() as db:
        asset = db.get(Asset, asset_id)
        if asset is None:  # the file was replaced while we worked
            return asset_id
        record = db.get(CreativeAnalysis, asset_id)
        if result is not None:
            if record is None:
                db.add(CreativeAnalysis(asset_id=asset_id, model=name, data=result))
            else:
                record.model, record.data = name, result
        elif status == "none" and record is not None:
            status, error = "done", ""
        if result is None and retry_after:
            status, error = _retry_message(prior_error, retry_after, error)
            if _evidence_ready(session_factory, asset_id):
                error = f"{error} Saved visual evidence will be reused."
        asset.analysis_status, asset.analysis_error = status, error
        db.commit()
    return asset_id
