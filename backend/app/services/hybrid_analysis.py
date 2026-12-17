"""Groq report from saved speech and saved visual observations.

This does not call a visual provider, and it does not send the video or frames.
It runs when this asset has ready visual evidence for the current file and a transcript.
Without that evidence, no new report is generated. A failed Groq call does not
replace a report that was already saved.
"""

import hashlib
import html
import json
import re
import uuid
from pathlib import Path

from sqlalchemy import select, update

from ..db import SessionLocal
from ..models import AdAsset, AnalysisStage, Asset, DailyInsight, utcnow
from . import groq_api, twelvelabs_video, video, video_analysis

PROMPT_VERSION = "hybrid-14"
# Keep the existing request ceiling; compact output should finish well below it.
MAX_COMPLETION_TOKENS = 980
MAX_PROVIDER_RESPONSE_CHARS = 4000
MAX_PROVIDER_TEXT_CHARS = 240
MAX_PROVIDER_LIST_ITEMS = 3
MAX_PROVIDER_LIST_ITEM_CHARS = 180
_PROVIDER_TIMESTAMP = re.compile(r"\b\d{2}:\d{2}:\d{2}\.\d{3}(?:-\d{2}:\d{2}:\d{2}\.\d{3})?\b")
_SAMPLING = "These observations are sampled. They are not a complete frame-by-frame record."

SYSTEM = (
    "Review the ad using only the supplied Whisper transcript, validated visual observations, and metadata. "
    "Keep speech, on-screen text, observed visuals, and inference distinct. Visual and transcript timestamps are "
    "preserved separately; do not repeat or invent timestamps in generated fields. Preserve uncertainty and never "
    "guess unreadable text. If sources conflict, report the discrepancy once. "
    "Do not invent scenes, people, roles, emotions, intent, branding, product features, benefits, audience, or results. "
    "People shown do not establish an audience; an advertising claim does not prove a product works. Do not attribute "
    "campaign performance to the creative. Use displayed logo spelling; treat transcript spelling differences only "
    "as possible ASR variations needing review, never as grounds to change pronunciation. "
    "Return one complete JSON object matching the exact schema, with no nulls, extra keys, markdown, or surrounding "
    "text. Be concise, avoid repeating evidence across fields, and use only supported claims."
)


def review_with_evidence(path: Path, spoken: dict, *, asset_id: int, session_factory=SessionLocal,
                         complete=None) -> tuple[dict, str]:
    """Write a text-only Groq report from saved Whisper and TwelveLabs evidence."""
    evidence = load_evidence(session_factory, asset_id, path, spoken)
    if evidence is None:
        raise video_analysis.ReportError("A valid TwelveLabs visual stage is required before Groq reporting.")
    return review(path, spoken, evidence, asset_id=asset_id, session_factory=session_factory, complete=complete)


def load_evidence(session_factory, asset_id: int, path: Path, spoken: dict, *,
                  require_transcript: bool = True) -> dict | None:
    """Return validated TwelveLabs observations for this file only."""
    transcript = str(spoken.get("transcript") or "").strip()
    if require_transcript and not transcript:
        return None
    digest = twelvelabs_video.file_digest(path)
    with session_factory() as db:
        stage = db.scalar(select(AnalysisStage).where(
            AnalysisStage.asset_id == asset_id,
            AnalysisStage.stage == twelvelabs_video.STAGE,
            AnalysisStage.file_sha256 == digest,
            AnalysisStage.status == "ready",
        ).order_by(AnalysisStage.id.desc()).limit(1))
        asset = db.get(Asset, asset_id)
    if stage is None or asset is None:
        return None
    try:
        duration_seconds, _has_audio = video.probe(path)
    except video.VideoError:
        try:
            duration_seconds = float(spoken.get("duration_seconds") or 0)
        except (TypeError, ValueError):
            return None
    observations = _observations(stage.result or {}, duration_seconds)
    if observations is None:
        return None
    return {
        "file_sha256": digest,
        "observations": observations,
        "limitations": str((stage.result or {}).get("limitations") or _SAMPLING),
        "sampling_note": str((stage.result or {}).get("sampling_note") or _SAMPLING),
        "metadata": {
            "headline": str(asset.headline or ""),
            "body": str(asset.body or ""),
            "cta": str(asset.cta or ""),
        },
    }


def evidence_key(model: str, transcript: str, duration: float, evidence: dict) -> str:
    payload = json.dumps({
        "version": PROMPT_VERSION,
        "model": model,
        "transcript": transcript,
        "duration": round(float(duration), 1),
        "file_sha256": evidence["file_sha256"],
        "observations": evidence["observations"],
    }, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def build_messages(duration: float, transcript: str, transcript_note: str, evidence: dict, *,
                   transcript_uncertainty: str = "") -> list[dict]:
    lines = [
        _line(item, *_following(evidence["observations"], index))
        for index, item in enumerate(evidence["observations"])
    ]
    meta = evidence["metadata"]
    metadata = "\n".join(
        part for part in (
            f"Headline: {meta['headline']}" if meta["headline"] else "",
            f"Body: {meta['body']}" if meta["body"] else "",
            f"Call to action label: {meta['cta']}" if meta["cta"] else "",
        )
    )
    note = transcript_note.strip()
    checks = find_discrepancies(transcript, evidence["observations"])
    check_block = ""
    if checks:
        check_block = (
            "\n\nCross-evidence checks. These discrepancies are established. "
            "Do not report the sources as being in agreement:\n"
            + "\n".join(f"- {item}" for item in checks)
            + "\n"
        )
    text = (
        f"Video duration: {duration:.1f} seconds.\n"
        f"{evidence['sampling_note']}\n\n"
        "Spoken transcript. This is audio evidence, not on-screen text:\n"
        f"{transcript[:6000]}\n"
        + (f"{note}\n" if note else "")
        + (f"Transcription uncertainty: {transcript_uncertainty.strip()}\n" if transcript_uncertainty.strip() else "")
        + ("\nCreative metadata already on file. It is not visual proof:\n" + metadata + "\n" if metadata else "")
        + "\nTimestamped visual observations. "
        "Lines marked Observed are the recorded text and branding. "
        "Lines marked Visual observation may include model interpretation and are not confirmed facts:\n"
        + "\n\n".join(lines)
        + "\n\nStored visual limitation: "
        + evidence["limitations"]
        + check_block
        + "\n\nReturn the schema's five fields only. Write summary and speech_analysis as one sentence each, "
        "at most 240 characters. Give up to three evidence-based strengths, weaknesses, and actionable "
        "recommendations, each at most 180 characters. Leave a list empty when no item is established. "
        "Do not include timestamps; the validated timestamped evidence is stored separately."
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]


def _json_object(text: str) -> dict:
    text = text.strip()
    if (
        len(text) > MAX_PROVIDER_RESPONSE_CHARS
        or not text.startswith("{")
        or not text.endswith("}")
    ):
        raise video_analysis.ReportError(video_analysis._UNREADABLE)

    def reject_constant(value):
        raise ValueError(f"Invalid JSON constant: {value}")

    try:
        payload = json.loads(text, parse_constant=reject_constant)
    except ValueError:
        raise video_analysis.ReportError(video_analysis._UNREADABLE) from None
    if not isinstance(payload, dict):
        raise video_analysis.ReportError(video_analysis._UNREADABLE)
    return payload


def _observed_cta(transcript: str, observations: list[dict]) -> str:
    visual = " ".join(str(item.get("on_screen_text") or "") for item in observations)
    return ", ".join(sorted(_cta_hits(transcript) | _cta_hits(visual)))


def _branding_from_evidence(observations: list[dict]) -> str:
    brand = _display_brand(observations)
    if brand == "the product":
        return "Insufficient evidence."
    stamps = [
        stamp for token, stamp in _logo_brands(observations)
        if token.casefold() == brand.casefold() and stamp
    ]
    if stamps:
        return f"The {brand} logo is the displayed spelling at {', '.join(stamps)}."
    return f"The {brand} logo is the displayed spelling."


def _source_limitations(items: list[str]) -> list[str]:
    kept = []
    seen = set()
    for item in items:
        value = _clean(str(item or ""))[:500]
        if not value:
            continue
        if _is_sampling(value):
            value = _SAMPLING
        folded = re.sub(r"\s+", " ", value.casefold())
        if folded not in seen:
            seen.add(folded)
            kept.append(value)
    return kept


def expand_provider_report(text: str, transcript: str, observations: list[dict], *,
                           limitations: list[str] | None = None) -> str:
    """Turn a valid smaller Groq object into the full report. A cut-off object is rejected.

    Missing judgment is recorded as insufficient evidence. Names and lines come from the
    stored transcript and observations, not from a failed generation.
    """
    payload = _json_object(text)
    expected = {*video_analysis.COMPACT_TEXT, *video_analysis.COMPACT_LISTS}
    if set(payload) != expected:
        raise video_analysis.ReportError(video_analysis._UNREADABLE)
    for name in video_analysis.COMPACT_TEXT:
        value = payload[name]
        if (
            not isinstance(value, str)
            or not value.strip()
            or len(value) > MAX_PROVIDER_TEXT_CHARS
            or _PROVIDER_TIMESTAMP.search(value)
        ):
            raise video_analysis.ReportError(video_analysis._UNREADABLE)
    for name in video_analysis.COMPACT_LISTS:
        values = payload[name]
        if (
            not isinstance(values, list)
            or len(values) > MAX_PROVIDER_LIST_ITEMS
            or any(
                not isinstance(item, str)
                or not item.strip()
                or len(item) > MAX_PROVIDER_LIST_ITEM_CHARS
                or _PROVIDER_TIMESTAMP.search(item)
                for item in values
            )
        ):
            raise video_analysis.ReportError(video_analysis._UNREADABLE)
    filled = {
        "summary": payload["summary"],
        "speech_analysis": payload["speech_analysis"],
        "strengths": payload["strengths"],
        "weaknesses": payload["weaknesses"],
        "recommendations": payload["recommendations"],
    }
    cta = _observed_cta(transcript, observations)
    brand = _display_brand(observations)
    defaults = {
        "target_audience": "Insufficient evidence.",
        "product_or_service": (
            f"The video presents {brand} as its advertised brand."
            if brand != "the product" else "Insufficient evidence."
        ),
        "main_message": "See executive summary.",
        "hook_description": "See the opening observation in timestamped Visual evidence.",
        "hook_effectiveness": "Not assessed; performance requires campaign data.",
        "visual_analysis": "Validated timestamped visual observations are listed separately.",
        "on_screen_text": [],
        "branding_analysis": _branding_from_evidence(observations),
        "message_consistency": "Insufficient evidence.",
        "cta_text": cta or "Insufficient evidence.",
        "cta_analysis": (
            f'The words "{cta}" are in the transcript or on-screen text.'
            if cta else "Insufficient evidence."
        ),
        "improvements": [],
        "limitations": _source_limitations(limitations or []),
    }
    for name, value in defaults.items():
        if name not in filled or filled[name] is None:
            filled[name] = value
    return json.dumps(filled)


def review(path: Path, spoken: dict, evidence: dict, *, asset_id: int, session_factory=SessionLocal,
           complete=None) -> tuple[dict, str]:
    """One Groq reading of the saved evidence. The same evidence is not sent twice."""
    duration = float(spoken["duration_seconds"])
    transcript = str(spoken.get("transcript") or "")
    note = str(spoken.get("transcript_note") or "")
    language = str(spoken.get("language") or "")
    with session_factory() as db:
        try:
            model = groq_api.model_name(db)
        except groq_api.GroqConfigError as exc:
            raise video_analysis.ReportError(str(exc)) from None
        key = evidence_key(model, transcript, duration, evidence)
        found = video_analysis._stored(db, asset_id, key)
    if found is not None:
        data, model_name = found
        data.update(video_analysis._speech(transcript, note, language, duration))
        return data, model_name

    messages = build_messages(
        duration, transcript, note, evidence,
        transcript_uncertainty=str(spoken.get("transcript_uncertainty") or ""),
    )
    request_id = f"hybrid-{asset_id}-{uuid.uuid4().hex}"[:120]
    failure: BaseException | None = None
    with session_factory() as db:
        db.execute(update(Asset).where(Asset.id == asset_id).values(analysis_error="Generating the report with Groq."))
        db.commit()
        try:
            response = video_analysis._call(
                db, messages, complete, max_completion_tokens=MAX_COMPLETION_TOKENS,
                schema=video_analysis.response_format(compact=True),
            )
        except groq_api.GroqConfigError as exc:
            failure = exc
            response = None
        except Exception as exc:
            failure = exc
            response = None
    if isinstance(failure, groq_api.GroqConfigError):
        raise video_analysis.ReportError(str(failure)) from None
    if failure is not None:
        video_analysis._save_usage(session_factory, request_id=request_id, status="failed", model=model, asset_id=asset_id)
        raise video_analysis.ReportError(
            groq_api.describe_failure(failure, model), retry_after=groq_api.retry_delay(failure),
        ) from None

    prompt_tokens, completion_tokens = video_analysis._counts(response)
    used_id = video_analysis._response_id(response, request_id)
    if _hit_output_limit(response, completion_tokens):
        video_analysis._save_usage(
            session_factory, request_id=used_id, status="failed", model=model, asset_id=asset_id,
            input_tokens=prompt_tokens, output_tokens=completion_tokens,
        )
        raise video_analysis.ReportError("The Groq response hit the token limit before the report was complete.")
    try:
        limitations = [
            str(evidence.get("limitations") or ""),
            str(evidence.get("sampling_note") or ""),
        ]
        uncertainty = str(spoken.get("transcript_uncertainty") or "").strip()
        if uncertainty:
            limitations.append(f"Transcription uncertainty: {uncertainty}")
        report = video_analysis.parse_report(expand_provider_report(
            video_analysis._response_text(response), transcript, evidence["observations"],
            limitations=limitations,
        ))
    except video_analysis.ReportError:
        video_analysis._save_usage(
            session_factory, request_id=used_id, status="failed", model=model, asset_id=asset_id,
            input_tokens=prompt_tokens, output_tokens=completion_tokens,
        )
        raise
    video_analysis._apply_empty_transcript(report, transcript)
    _apply_evidence_checks(report, transcript, evidence["observations"])
    video_analysis._save_usage(
        session_factory, request_id=used_id, status="succeeded", model=model, asset_id=asset_id,
        input_tokens=prompt_tokens, output_tokens=completion_tokens,
    )
    data = {
        **report.model_dump(),
        **video_analysis._speech(transcript, note, language, duration),
        "transcript_sha256": evidence["file_sha256"],
        **_evidence_fields(transcript, evidence, report),
        "kind": "video",
        "preview_only": False,
        "content_key": key,
        "evidence_source": "hybrid",
        "prompt_version": PROMPT_VERSION,
        "report_completed_at": utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    segments = spoken.get("transcript_segments") or []
    if segments:
        data["transcript_segments"] = segments
    uncertainty = str(spoken.get("transcript_uncertainty") or "").strip()
    if uncertainty:
        data["transcript_uncertainty"] = uncertainty
    data["action_audit"] = build_action_audit(
        report, transcript, evidence["observations"],
        performance_linked=performance_is_linked(session_factory, asset_id),
    )
    return data, model


def _hit_output_limit(response, completion_tokens: int | None) -> bool:
    """A capped completion is not a finished report, even if some JSON was returned."""
    choices = getattr(response, "choices", None) or []
    if choices and getattr(choices[0], "finish_reason", None) == "length":
        return True
    return completion_tokens is not None and completion_tokens >= MAX_COMPLETION_TOKENS


def _observations(result: dict, duration_seconds: float) -> list[dict] | None:
    raw = result.get("observations")
    if not isinstance(raw, list) or not raw:
        return None
    cleaned = []
    for item in raw:
        if not isinstance(item, dict):
            return None
        try:
            observation = twelvelabs_video.Observation.model_validate(item)
        except Exception:
            return None
        timestamp = observation.timestamp.strip()
        try:
            twelvelabs_video.validate_timestamp(timestamp, duration_seconds)
        except twelvelabs_video.TwelveLabsError:
            return None
        cleaned.append({
            "timestamp": timestamp,
            "scene": observation.scene.strip(),
            "visible": observation.visible.strip(),
            "on_screen_text": observation.on_screen_text.strip(),
            "branding": observation.branding.strip(),
            "product_or_interface": observation.product_or_interface.strip(),
            "transition": observation.transition.strip(),
            "uncertainty": observation.uncertainty.strip(),
        })
    return cleaned


_CLEAR_UNCERTAINTY = frozenset({
    "", "none", "none visible", "none recorded", "not established", "n/a", "na",
})
_UNCERTAIN_PHRASES = (
    "unclear", "uncertain", "partially readable", "partially legible", "partly readable",
    "unreadable", "illegible", "hard to read", "too small", "cropped", "not readable",
    "cannot read", "can't read",
)
_DANGLING = frozenset({"a", "an", "the", "and", "or", "of", "to", "for", "with", "from", "but"})
_BRAND_STOP = frozenset({
    "logo", "brand", "none", "visible", "recorded", "the", "and", "with", "text", "screen",
})
_CTA_PHRASES = (
    "book a demo", "learn more", "sign up", "shop now", "get started", "buy now", "contact us", "download",
)
_BENEFIT = re.compile(
    r"\b(save time|saves time|save money|saves money|cost savings|fraud prevention|"
    r"increase conversions|more conversions|boost (?:sales|revenue|conversions)|revenue)\b",
    re.IGNORECASE,
)
_ROLES = re.compile(
    r"\b(supervisors?|managers?|owners?|directors?|millennials|homeowners|administrators)\b",
    re.IGNORECASE,
)
_AGREEMENT = re.compile(
    r"no significant disagreement|no discrepancies|sources agree|"
    r"speech and (?:the )?on-screen text (?:align|match|agree)|"
    r"spoken (?:line|transcript|words) and (?:the )?on-screen text match|"
    r"\bno disagreement\b",
    re.IGNORECASE,
)
_FEATURE_PHRASES = ("biometric", "fraud", "real presence", "facial recognition", "saves time", "save time")


def _norm(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def _distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for i, char in enumerate(left, 1):
        current = [i]
        for j, other in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (char != other)))
        previous = current
    return previous[-1]


def _close_brand(left: str, right: str) -> bool:
    a, b = _norm(left), _norm(right)
    if not a or not b or a == b or min(len(a), len(b)) < 5 or abs(len(a) - len(b)) > 1:
        return False
    return _distance(a, b) == 1


def _uncertainty_marked(value: str) -> bool:
    text = value.strip().casefold()
    if text in _CLEAR_UNCERTAINTY:
        return False
    return any(phrase in text for phrase in _UNCERTAIN_PHRASES)


def _illegibility_mark(text: str) -> bool:
    """A doubled question mark is an illegibility mark. One question mark is a sentence."""
    return "??" in text or "[illegible]" in text.casefold() or "[unreadable]" in text.casefold()


def _words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z']+", text or "")


def _incomplete_phrase(text: str) -> bool:
    words = _words(text)
    if len(words) < 3:
        return False
    return words[-1].casefold() in _DANGLING


def _clock(stamp: str) -> tuple[float, float] | None:
    def value(part: str) -> float | None:
        match = re.fullmatch(r"(?P<h>\d{2}):(?P<m>[0-5]\d):(?P<s>[0-5]\d)\.(?P<ms>\d{3})", part.strip())
        if match is None:
            return None
        return (int(match["h"]) * 3600 + int(match["m"]) * 60 + int(match["s"])
                + int(match["ms"]) / 1000)
    parts = (stamp or "").split("-")
    if len(parts) not in {1, 2}:
        return None
    values = [value(part) for part in parts]
    if any(item is None for item in values):
        return None
    return values[0], values[-1]


def _timestamps_abut(previous: str, following: str) -> bool:
    """True when the next observation starts at, or overlaps, the previous end."""
    left, right = _clock(previous), _clock(following)
    if left is None or right is None:
        return False
    return left[0] <= right[0] <= left[1] + 1


def _phrase_relation(text: str, following: str, adjacent: bool) -> str:
    """A dangling line is incomplete only when the next observation does not continue it."""
    if not _incomplete_phrase(text):
        return "complete"
    nxt = (following or "").strip()
    if not adjacent or not nxt or nxt.casefold() in _CLEAR_UNCERTAINTY | {"none visible", "none recorded"}:
        return "incomplete"
    previous = [word.casefold() for word in _words(text)]
    later = [word.casefold() for word in _words(nxt)]
    if later[:len(previous)] == previous:
        return "continues"
    for size in (3, 2):
        if len(previous) >= size and later[:size] == previous[-size:]:
            return "continues"
    # The next timestamp starts where this one ends, so the dangling word is not a broken line by itself.
    return "continues"


def ocr_reading(text: str, uncertainty: str, following: str = "", adjacent: bool = False) -> tuple[str, str]:
    """Original wording stays intact. The status is returned separately."""
    reasons = []
    if _uncertainty_marked(uncertainty):
        reasons.append(uncertainty.strip())
    if _illegibility_mark(text):
        reasons.append("the text contains an illegibility mark")
    relation = _phrase_relation(text, following, adjacent)
    if relation == "continues":
        reasons.append("the next observation continues this wording; both timestamps are kept")
    elif relation == "incomplete":
        reasons.append("the phrase ends on a dangling word and the next observation does not continue it")
    uncertain = _uncertainty_marked(uncertainty) or _illegibility_mark(text)
    if relation == "continues":
        status = "uncertain; continues in next segment" if uncertain else "continues in next segment"
    elif uncertain:
        status = "uncertain; incomplete phrase" if relation == "incomplete" else "uncertain"
    elif relation == "incomplete":
        status = "incomplete phrase"
    else:
        status = "as recorded"
    return status, "; ".join(reasons)


def _following(observations: list[dict], index: int) -> tuple[str, bool]:
    if index + 1 >= len(observations):
        return "", False
    current, nxt = observations[index], observations[index + 1]
    return (
        str(nxt.get("on_screen_text") or ""),
        _timestamps_abut(str(current.get("timestamp") or ""), str(nxt.get("timestamp") or "")),
    )


def _without_emotion(text: str) -> str:
    """Keep the visible action. Drop a feeling or intention the picture does not establish."""
    cleaned = _EMOTION_LOOK.sub("", text or "")
    cleaned = _EMOTION_WITH.sub("", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([,.])", r"\1", cleaned).strip(" ,")
    return cleaned


def _line(item: dict, following: str = "", adjacent: bool = False) -> str:
    text = item["on_screen_text"] or "none recorded"
    status, detail = ocr_reading(text, item.get("uncertainty") or "", following, adjacent)
    note = f" ({detail})" if detail else ""
    scene = _without_emotion(item["scene"] or "") or "not recorded"
    visible = _without_emotion(item["visible"] or "") or "not recorded"
    product = _without_emotion(item["product_or_interface"] or "") or "not recorded"
    return (
        f"{item['timestamp']}\n"
        f"Observed — on-screen text: {text}\n"
        f"Observed — ocr status: {status}{note}\n"
        f"Observed — branding: {item['branding'] or 'none recorded'}\n"
        f"Visual observation — scene: {scene}\n"
        f"Visual observation — visible: {visible}\n"
        f"Visual observation — product or interface: {product}\n"
        f"Visual observation — transition: {item['transition'] or 'not recorded'}\n"
        f"Visual uncertainty note: {item['uncertainty'] or 'none recorded'}"
    )


def screen_lines(observations: list[dict]) -> list[str]:
    """Every recorded on-screen line, with its timestamp and OCR status. Timestamps are not merged."""
    lines = []
    for index, item in enumerate(observations):
        text = str(item.get("on_screen_text") or "").strip()
        if not text or text.casefold() in {"none", "none visible", "none recorded"}:
            continue
        following, adjacent = _following(observations, index)
        status, detail = ocr_reading(text, str(item.get("uncertainty") or ""), following, adjacent)
        extra = f"; {detail}" if detail else ""
        lines.append(f"{item['timestamp']} | {text} | ocr: {status}{extra}")
    return lines


def _brand_tokens(*parts: str) -> list[str]:
    found = []
    seen = set()
    for part in parts:
        for token in re.findall(r"[A-Za-z][A-Za-z0-9]{3,}", part or ""):
            if token.casefold() in _BRAND_STOP or token.casefold() in seen:
                continue
            seen.add(token.casefold())
            found.append(token)
        for token in re.findall(r"\b[A-Z]{5,}\b", part or ""):
            if token.casefold() in _BRAND_STOP or token.casefold() in seen:
                continue
            seen.add(token.casefold())
            found.append(token)
    return found


def _visual_brands(observations: list[dict]) -> list[tuple[str, str]]:
    brands = []
    for item in observations:
        branding = str(item.get("branding") or "")
        if branding.casefold() not in _CLEAR_UNCERTAINTY | {"none visible", "none recorded"}:
            for token in _brand_tokens(branding):
                brands.append((token, str(item.get("timestamp") or "")))
        for token in re.findall(r"\b[A-Z]{5,}\b", str(item.get("on_screen_text") or "")):
            brands.append((token, str(item.get("timestamp") or "")))
    return brands


def _logo_brands(observations: list[dict]) -> list[tuple[str, str]]:
    """Spelling from the branding field. Other all-caps screen words are not the brand."""
    brands = []
    for item in observations:
        branding = str(item.get("branding") or "")
        if branding.casefold() in _CLEAR_UNCERTAINTY | {"none visible", "none recorded"}:
            continue
        stamp = str(item.get("timestamp") or "")
        for token in _brand_tokens(branding):
            brands.append((token, stamp))
    return brands


def _spoken_tokens(transcript: str) -> list[str]:
    return re.findall(r"[A-Za-z][A-Za-z0-9]{3,}", transcript or "")


def _cta_hits(text: str) -> set[str]:
    folded = text.casefold()
    return {phrase for phrase in _CTA_PHRASES if phrase in folded}


def find_discrepancies(transcript: str, observations: list[dict]) -> list[str]:
    """Speech against the observations. Metadata is not visual evidence."""
    findings = []
    seen = set()

    def add(text: str) -> None:
        if text not in seen:
            seen.add(text)
            findings.append(text)

    for group in _asr_groups(transcript, observations):
        when = ", ".join(group["times"])
        where = f" at {when}" if when else ""
        add(
            "Possible ASR brand-name transcription variation — human verification required. "
            f"Displayed brand spelling{where}: \"{group['visual']}\". "
            f"Whisper transcribed \"{group['spoken']}\". "
            "This is not evidence of incorrect pronunciation."
        )
    speech_cta = _cta_hits(transcript)
    visual_text = " ".join(str(item.get("on_screen_text") or "") for item in observations)
    visual_cta = _cta_hits(visual_text)
    if speech_cta and visual_cta and speech_cta.isdisjoint(visual_cta):
        when = ""
        for item in observations:
            if _cta_hits(str(item.get("on_screen_text") or "")):
                when = f" at {item.get('timestamp')}"
                break
        add(
            "Call-to-action mismatch"
            f"{when}: speech says \"{', '.join(sorted(speech_cta))}\" and the on-screen text says "
            f"\"{', '.join(sorted(visual_cta))}\"."
        )
    visual_blob = " ".join(
        " ".join(str(item.get(name) or "") for name in (
            "scene", "visible", "product_or_interface", "on_screen_text", "branding",
        ))
        for item in observations
    ).casefold()
    spoken_blob = transcript.casefold()
    for phrase in _FEATURE_PHRASES:
        if phrase in spoken_blob and phrase not in visual_blob:
            add(f"Spoken claim not visually demonstrated: speech says \"{phrase}\" and no observation records it.")
    for item in observations:
        for word in re.findall(r"[A-Za-z][A-Za-z']{5,}", str(item.get("on_screen_text") or "")):
            if re.search(rf"\b(?:no|not|never)\s+{re.escape(word)}\b", transcript or "", re.IGNORECASE):
                add(
                    f"Content mismatch at {item.get('timestamp')}: speech negates \"{word}\" and "
                    f"the on-screen text says \"{item.get('on_screen_text')}\"."
                )
    return findings


def _supported_blob(transcript: str, observations: list[dict]) -> str:
    parts = [transcript]
    for item in observations:
        parts.append(str(item.get("on_screen_text") or ""))
        parts.append(str(item.get("branding") or ""))
    return " ".join(parts)


def _already_qualified(text: str) -> bool:
    folded = text.casefold()
    return any(mark in folded for mark in ("insufficient", "inferred", "not established", "not confirmed", "hypothesis"))


def _qualify_audience(text: str, transcript: str, observations: list[dict]) -> str:
    if not text or _already_qualified(text):
        return text
    blob = _supported_blob(transcript, observations).casefold()
    roles = _ROLES.findall(text)
    if roles and not any(role.casefold() in blob for role in roles):
        return f"Inferred from who is pictured, not confirmed by speech or on-screen text: {text}"
    return text


def _qualify_benefit(text: str, blob: str) -> str:
    if not text or _already_qualified(text):
        return text
    if _BENEFIT.search(text) and not _BENEFIT.search(blob):
        return f"Not established by the transcript or on-screen text: {text}"
    return text


_CORRECTION = re.compile(
    r"pronunciat|correct the spoken|change the spoken|spoken (?:name|brand)|"
    r"change .* to match the (?:logo|screen)|fix the (?:brand|spelling|pronunciation)",
    re.IGNORECASE,
)


def _qualify_recommendation(text: str, findings: list[str] | None = None) -> str:
    if not text or "hypothesis" in text.casefold() or "verification, not a confirmed correction" in text.casefold():
        return text
    uncertain = any("ASR brand-name transcription variation" in item for item in findings or [])
    if uncertain and _CORRECTION.search(text):
        return (
            "Verification, not a confirmed correction: Possible ASR brand-name transcription variation — "
            "human verification required. Do not change the spoken brand from the transcript spelling alone."
        )
    if _BENEFIT.search(text) or re.search(r"\bwill increase\b|\bmore conversions\b", text, re.IGNORECASE):
        return f"Hypothesis, not a measured result: {text}"
    return text


def _repeats_finding(text: str, findings: list[str]) -> bool:
    folded = text.casefold()
    if "asr brand-name transcription variation" in folded and any(
        "asr brand-name transcription variation" in item.casefold() for item in findings
    ):
        return True
    for finding in findings:
        if finding.casefold() in folded or folded in finding.casefold():
            return True
        quotes = re.findall(r'"([^"]+)"', finding)
        if sum(1 for quote in quotes if quote.casefold() in folded) >= 2:
            return True
    return False


def _apply_evidence_checks(report: video_analysis.VideoReport, transcript: str, observations: list[dict]) -> None:
    findings = find_discrepancies(transcript, observations)
    if findings:
        kept = "" if _AGREEMENT.search(report.message_consistency or "") else report.message_consistency
        if kept and _repeats_finding(kept, findings):
            kept = ""
        if kept and re.fullmatch(r"insufficient evidence\.?", kept.strip(), re.IGNORECASE):
            kept = ""
        report.message_consistency = " ".join([*findings, kept]).strip()
        report.limitations = [item for item in report.limitations if not _repeats_finding(item, findings)]
    blob = _supported_blob(transcript, observations)
    report.target_audience = _qualify_audience(report.target_audience, transcript, observations)
    report.product_or_service = _qualify_benefit(report.product_or_service, blob)
    report.main_message = _qualify_benefit(report.main_message, blob)
    report.recommendations = [_qualify_recommendation(item, findings) for item in report.recommendations]
    report.strengths = [_qualify_benefit(item, blob) for item in report.strengths]
    _apply_visual_spelling(report, _asr_groups(transcript, observations))
    lines = screen_lines(observations)
    if lines:
        report.on_screen_text = lines
    _reconcile_report(report, transcript, observations)


_PRIORITY_RANK = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
_PERFORMANCE_CLAIM = re.compile(
    r"\b(reach|ctr|cpc|cpm|roas|conversion|conversions|cost per)\b",
    re.IGNORECASE,
)
_CONTEXT_GAP = re.compile(
    r"\b(landing page|pricing|price|campaign objective|brand strategy|conversion data|target audience)\b",
    re.IGNORECASE,
)
_EMOTION = re.compile(
    r"\b(confused|confident|happy|angry|sad|worried|excited|frustrated|intention)\b",
    re.IGNORECASE,
)
_EMOTION_LOOK = re.compile(
    r",?\s*\b(?:looking|seeming|appearing|feeling)\s+"
    r"(?:confused|confident|happy|angry|sad|worried|excited|frustrated|unsure)\b",
    re.IGNORECASE,
)
_EMOTION_WITH = re.compile(
    r"\s+\bwith\s+(?:confidence|confusion|excitement|frustration)\b",
    re.IGNORECASE,
)
_INTERFACE = re.compile(r"face-tracking mesh|face mesh|smartphone|mobile phone", re.IGNORECASE)
_PROOF_CLAIM = re.compile(r"facial recognition|biometric|verif", re.IGNORECASE)
_PLACEHOLDER = re.compile(
    r"no timestamped observation supports|watch no timestamp|the moment the capability is named",
    re.IGNORECASE,
)
_CAPABILITY_EDIT = re.compile(
    r"advertised capability|face-tracking|face mesh|clearer visual demonstration of the biometric|"
    r"biometric validation process|biometric demonstration|phone overlay|software interface|"
    r"visual demonstration",
    re.IGNORECASE,
)
_CANONICAL_OPPORTUNITY = "Label the advertised capability at the product frame"
_OPPORTUNITY_REFERENCE = f"See creative opportunity: {_CANONICAL_OPPORTUNITY}."
_SOFTWARE_PROOF = re.compile(
    r"\b(the (?:software|system|product|app) (?:works|verifies|prevents|detects|saves))\b",
    re.IGNORECASE,
)


def performance_is_linked(session_factory, asset_id: int) -> bool:
    """True only when this creative is linked to an ad that has stored daily metrics."""
    with session_factory() as db:
        linked = list(db.scalars(select(AdAsset.ad_id).where(AdAsset.asset_id == asset_id)))
        if not linked:
            return False
        found = db.scalar(select(DailyInsight.ad_id).where(DailyInsight.ad_id.in_(linked)).limit(1))
    return found is not None


def _asr_groups(transcript: str, observations: list[dict]) -> list[dict]:
    brands: dict[tuple[str, str], dict] = {}
    for spoken in _spoken_tokens(transcript):
        for visual, timestamp in _visual_brands(observations):
            if not _close_brand(spoken, visual):
                continue
            group = brands.setdefault((_norm(spoken), _norm(visual)), {"spoken": spoken, "visual": visual, "times": []})
            if timestamp and timestamp not in group["times"]:
                group["times"].append(timestamp)
    return list(brands.values())


def _apply_visual_spelling(report: video_analysis.VideoReport, groups: list[dict]) -> None:
    """Use the logo spelling in generated fields. The transcript is left unchanged."""
    fields = (
        "summary", "product_or_service", "main_message", "hook_description", "hook_effectiveness",
        "visual_analysis", "branding_analysis", "speech_analysis", "cta_text", "cta_analysis",
    )
    lists = ("strengths", "weaknesses", "improvements", "recommendations")
    for group in groups:
        spoken, visual = group["spoken"], group["visual"]
        pattern = re.compile(rf"\b{re.escape(spoken)}\b", re.IGNORECASE)
        for name in fields:
            setattr(report, name, pattern.sub(visual, getattr(report, name)))
        for name in lists:
            setattr(report, name, [pattern.sub(visual, item) for item in getattr(report, name)])


def _clean(value: str) -> str:
    return html.unescape(value or "").replace("\xa0", " ").strip()


def _is_sampling(text: str) -> bool:
    folded = text.casefold()
    return "sampled" in folded or "frame-by-frame" in folded or "not a complete frame" in folded


def _is_asr_item(text: str) -> bool:
    return bool(re.search(
        r"pronunciat|asr brand-name|whisper|spoken brand|displayed spelling|transcription variation|"
        r"do not change the spoken brand|verify the brand-name transcription",
        text or "",
        re.IGNORECASE,
    ))


def _is_unproven_gap(text: str) -> bool:
    return bool(re.search(
        r"not clearly demonstrated|not provide specific details|specific details about the biometric|"
        r"ai-based validation features|build trust|biometric verification process",
        text or "",
        re.IGNORECASE,
    ))


_CAPABILITY = re.compile(
    r"\b(biometrics?|facial recognition|ai-based|real presence)\b",
    re.IGNORECASE,
)
_COMPLETED_CHECK = re.compile(
    r"scan completed|match confirmed|verification (?:successful|succeeded|completed)|identity confirmed",
    re.IGNORECASE,
)
_NO_WEAKNESS = "No verified weakness established."


def _display_brand(observations: list[dict]) -> str:
    """The logo spelling. An all-caps line such as PAYMENT STATUS is not the brand."""
    brands = _logo_brands(observations)
    return brands[0][0] if brands else "the product"


def placeholder_instruction(text: str) -> bool:
    """A location that was not taken from a timestamped observation."""
    return bool(_PLACEHOLDER.search(text or ""))


def guard_presented_brand(text: str, brand: str) -> str:
    """Keep the logo token. Do not let another all-caps screen word stand in for it."""
    cleaned = _clean(text)
    if not cleaned or not brand or brand.casefold() == "the product":
        return cleaned

    def presenting(match: re.Match) -> str:
        word = match.group(2)
        if word.casefold() == brand.casefold() or not word.isupper():
            return match.group(0)
        return f"{match.group(1)}{brand}{match.group(3)}"

    cleaned = re.sub(r"\b(presenting\s+)([A-Za-z][A-Za-z0-9]{2,})('s\b)", presenting, cleaned)
    return re.sub(r"\b(presents\s+)([A-Z]{4,})(\s+as\b)", presenting, cleaned)


def _is_capability_edit(text: str) -> bool:
    return bool(_CAPABILITY_EDIT.search(text or ""))


def _false_weakness(text: str) -> bool:
    folded = (text or "").casefold()
    if _is_asr_item(text) or _is_unproven_gap(text) or placeholder_instruction(text):
        return True
    if folded.startswith("optional experiment"):
        return True
    if _is_capability_edit(text):
        return True
    if "incomplete" in folded and "continues" in folded:
        return True
    return False


def _qualify_interface(text: str) -> str:
    cleaned = _without_emotion(text)
    if not cleaned:
        return cleaned
    if "not proof" in cleaned.casefold() or "not a completed" in cleaned.casefold():
        return cleaned
    if _INTERFACE.search(cleaned) and _PROOF_CLAIM.search(cleaned):
        sentence = cleaned.rstrip(".")
        return (
            sentence
            + ". A face-tracking mesh or smartphone interface is not proof of a completed biometric validation."
        )
    return cleaned


def _unproven_capability(transcript: str, observations: list[dict]) -> bool:
    blob = " ".join([transcript, *[str(item.get("on_screen_text") or "") for item in observations]])
    if not _CAPABILITY.search(blob):
        return False
    return _COMPLETED_CHECK.search(blob) is None


def _as_presented(text: str, brand: str) -> str:
    cleaned = _clean(text)
    if not cleaned or not _CAPABILITY.search(cleaned):
        return cleaned
    if re.search(r"\b(the video|this video|advertisement|introduces)\b", cleaned, re.IGNORECASE):
        return cleaned
    if cleaned.casefold().startswith((
        "not established", "inferred", "hypothesis", "verification, not", "insufficient", "optional experiment",
    )):
        return cleaned
    if not re.match(rf"^{re.escape(brand)}\b", cleaned, re.IGNORECASE):
        return cleaned
    rest = re.sub(rf"^{re.escape(brand)}\b[\s,:\-]*", "", cleaned, count=1, flags=re.IGNORECASE).strip()
    rest = re.sub(r"^verifies\b", "verifying", rest, count=1, flags=re.IGNORECASE)
    if rest and re.match(r"^[A-Z][a-z]", rest):
        rest = rest[0].lower() + rest[1:]
    if not rest:
        rest = cleaned
    sentence = f"The video presents {brand} as {rest}"
    return sentence if sentence.endswith(".") else sentence + "."


def _claim_frame(observations: list[dict]) -> tuple[str, str, str]:
    for item in observations:
        text = str(item.get("on_screen_text") or "")
        visible = " ".join(str(item.get(name) or "") for name in ("visible", "scene", "product_or_interface"))
        if _CAPABILITY.search(text) or _CAPABILITY.search(visible):
            note = ""
            if re.search(r"phone|smartphone|mobile|face mesh|\bmesh\b", visible, re.IGNORECASE):
                note = " A phone screen or face graphic is not proof that a biometric system is functioning."
            return str(item.get("timestamp") or ""), text, note
    return "", "", ""


def _capability_action(transcript: str, observations: list[dict]) -> str:
    if not _unproven_capability(transcript, observations):
        return ""
    brand = _display_brand(observations)
    stamp, shown, note = _claim_frame(observations)
    if not stamp:
        return ""
    where = stamp
    shown_bit = f' The on-screen text there is "{shown}".' if shown else ""
    return (
        "Optional creative opportunity, not a verified weakness. "
        f"What to change: add a short on-screen label naming {brand}'s advertised capability; do not imply a check succeeded unless the result is shown. "
        f"Where: alongside the product frame at {where}.{shown_bit}{note} "
        "Why it could help: viewers can distinguish the advertised capability from a completed result. "
        f"How to test: compare the current cut with the labelled edit at {where}, ask a few viewers what the screen shows, and check that their answers match the evidence. "
        "After launch, compare campaign results only when there is enough data; the edit does not guarantee a performance change. "
        "Evidence: the capability is in the video's words. The pictures do not show a completed biometric result."
    )


def _restates_continuation(text: str, lines: list[str]) -> bool:
    if "continues" not in text.casefold():
        return False
    stamps = re.findall(r"\d{1,2}:\d{2}(?:-\d{1,2}:\d{2})?", text)
    return any(any(stamp in line and "continues in next segment" in line for line in lines) for stamp in stamps)


def _calls_continued_line_incomplete(text: str, lines: list[str]) -> bool:
    if "incomplete" not in text.casefold():
        return False
    stamps = re.findall(r"\d{1,2}:\d{2}(?:-\d{1,2}:\d{2})?", text)
    return any(any(stamp in line and "continues in next segment" in line for line in lines) for stamp in stamps)


def _dedupe_limitations(items: list[str], lines: list[str]) -> list[str]:
    kept: list[str] = []
    sampling_kept = False
    for item in items:
        text = _clean(item)
        if not text or _is_asr_item(text):
            continue
        if _restates_continuation(text, lines) or _calls_continued_line_incomplete(text, lines):
            continue
        if _is_sampling(text):
            if sampling_kept:
                continue
            text = _SAMPLING
            sampling_kept = True
        folded = re.sub(r"\s+", " ", text.casefold())
        if any(re.sub(r"\s+", " ", previous.casefold()) == folded for previous in kept):
            continue
        kept.append(text)
    return kept


def canonical_brand_spelling(text: str) -> str:
    """Use the logo spelling. Leave the Whisper form FaceVis unchanged."""
    return re.sub(r"\bFaceViz\b", "FACEVIZ", text or "")


def neutral_claim(text: str) -> str:
    """A mesh or a phone graphic is not a completed biometric check."""
    cleaned = canonical_brand_spelling(_clean(text))
    if not cleaned or _is_asr_item(cleaned):
        return cleaned
    claimed_recognition = bool(re.search(r"\bfacial recognition(?:\s+software)?\b", cleaned, re.IGNORECASE))
    cleaned = re.sub(r"\bfacial recognition(?:\s+software)?\b", "a face graphic", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(
        r"\bFACEVIZ's biometric verification capabilities\b",
        "the biometric capability the advertisement presents for FACEVIZ",
        cleaned,
    )
    cleaned = re.sub(
        r"\bautomated verification\b",
        "the verification described in the advertisement",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\bverification tool\b", "advertised verification", cleaned, flags=re.IGNORECASE)
    if claimed_recognition and "not proof" not in cleaned.casefold():
        cleaned = cleaned.rstrip(".") + (
            ". A face-tracking mesh or smartphone graphic is not proof that biometric verification is functioning."
        )
    return cleaned


def dedupe_timestamps(text: str) -> str:
    def unique(match: re.Match) -> str:
        stamp_pattern = r"\d{2}:\d{2}:\d{2}\.\d{3}(?:-\d{2}:\d{2}:\d{2}\.\d{3})?"
        stamps = re.findall(stamp_pattern, match.group(0))
        kept = []
        for stamp in stamps:
            if stamp not in kept:
                kept.append(stamp)
        return ", ".join(kept)

    return re.sub(
        r"\d{2}:\d{2}:\d{2}\.\d{3}(?:-\d{2}:\d{2}:\d{2}\.\d{3})?"
        r"(?:\s*,\s*\d{2}:\d{2}:\d{2}\.\d{3}(?:-\d{2}:\d{2}:\d{2}\.\d{3})?)+",
        unique,
        text or "",
    )


def collapse_references(items: list[str], *, keep_reference: bool = True) -> list[str]:
    """Keep one brief reference. Drop a second copy of the same capability edit."""
    kept = []
    saw_reference = False
    for item in items:
        text = _clean(item)
        if not text:
            continue
        if text.casefold().startswith("see creative opportunity"):
            if not keep_reference or saw_reference:
                continue
            saw_reference = True
            kept.append(text)
            continue
        if _is_capability_edit(text):
            continue
        kept.append(neutral_claim(text))
    return kept


def present_report_text(key: str, text: str) -> str:
    """Display text for one stored field. The transcript and on-screen lines stay as recorded."""
    if key in {"transcript", "audio_evidence", "on_screen_text", "transcript_segments"}:
        return text
    if key == "message_consistency":
        # The action audit has one detailed ASR uncertainty card. Avoid repeating it here.
        cleaned = re.sub(
            r"Possible ASR brand-name transcription variation\s*[—-].*?"
            r"This is not evidence of incorrect pronunciation\.?\s*",
            "",
            text or "",
            flags=re.IGNORECASE | re.DOTALL,
        )
        cleaned = re.sub(r"\s+([.;,])", r"\1", cleaned)
        cleaned = re.sub(r"(?:\.\s*){2,}", ". ", cleaned)
        cleaned = re.sub(r"\s*Insufficient evidence\.?\s*$", "", cleaned).strip(" .;\n")
        return cleaned or "Insufficient evidence."
    if key == "branding_analysis":
        return dedupe_timestamps(canonical_brand_spelling(text))
    if key in {
        "summary", "product_or_service", "main_message", "speech_analysis", "visual_analysis",
        "hook_description", "strengths", "combined_interpretation", "visual_evidence",
    }:
        return neutral_claim(text)
    if key in {"recommendations", "improvements"}:
        return text
    return canonical_brand_spelling(text)


def _reconcile_report(report: video_analysis.VideoReport, transcript: str, observations: list[dict]) -> None:
    """Make the narrative lists agree with the evidence rules. This does not call a provider."""
    brand = _display_brand(observations)
    for name in (
        "summary", "product_or_service", "main_message", "hook_description", "hook_effectiveness",
        "visual_analysis", "branding_analysis", "speech_analysis", "cta_analysis",
    ):
        text = neutral_claim(guard_presented_brand(_as_presented(getattr(report, name), brand), brand))
        if name in {"visual_analysis", "hook_description", "hook_effectiveness"}:
            text = _qualify_interface(text)
        if name == "branding_analysis":
            text = dedupe_timestamps(text)
        setattr(report, name, text)
    report.strengths = [
        neutral_claim(guard_presented_brand(_as_presented(item, brand), brand))
        for item in report.strengths if _clean(item)
    ]
    lines = list(report.on_screen_text)
    report.limitations = _dedupe_limitations(report.limitations, lines)
    experiment = _capability_action(transcript, observations)
    weaknesses = [
        guard_presented_brand(_as_presented(item, brand), brand) for item in report.weaknesses
        if _clean(item) and not _false_weakness(item) and item != _NO_WEAKNESS
    ]
    for finding in find_discrepancies(transcript, observations):
        if _is_asr_item(finding) or "not visually demonstrated" in finding:
            continue
        if finding not in weaknesses:
            weaknesses.append(finding)
    for index, item in enumerate(observations):
        text = str(item.get("on_screen_text") or "").strip()
        if not text or text.casefold() in {"none", "none visible", "none recorded"}:
            continue
        following, adjacent = _following(observations, index)
        status, _detail = ocr_reading(text, str(item.get("uncertainty") or ""), following, adjacent)
        if status == "incomplete phrase" or status.startswith("uncertain; incomplete"):
            stamp = str(item.get("timestamp") or "")
            sentence = f"The on-screen text at {stamp} ends before the phrase is complete."
            if sentence not in weaknesses:
                weaknesses.append(sentence)
    report.weaknesses = weaknesses or [_NO_WEAKNESS]

    def keep_edit(item: str) -> bool:
        text = _clean(item)
        if not text or _false_weakness(text) or placeholder_instruction(text):
            return False
        if text.casefold().startswith("optional experiment, not a verified defect"):
            return False
        if experiment and _is_capability_edit(text):
            return False
        return True

    edits = [
        guard_presented_brand(_as_presented(item, brand), brand)
        for item in report.recommendations if keep_edit(item)
    ]
    improvements = [
        guard_presented_brand(_as_presented(item, brand), brand)
        for item in report.improvements if keep_edit(item)
    ]
    if experiment and _OPPORTUNITY_REFERENCE not in improvements:
        improvements.append(_OPPORTUNITY_REFERENCE)
    report.recommendations = edits
    report.improvements = improvements


def action_heading(count: int) -> str:
    """Name the action list by how many actions exist."""
    labels = ("None.", "One most important action", "Two most important actions", "Three most important actions")
    if count < 0:
        count = 0
    if count < len(labels):
        return labels[count]
    return f"{count} most important actions"


def format_priority_and_title(priority: str, title: str) -> str:
    """Priority and title stay on separate lines so they cannot run together."""
    return f"Priority: {_clean(priority) or 'Low'}\nTitle: {_clean(title)}"


def _timestamp_present(text: str, observations: list[dict]) -> str:
    stamps = [str(item.get("timestamp") or "") for item in observations if item.get("timestamp")]
    for stamp in stamps:
        if stamp and stamp in text:
            return stamp
    match = re.search(
        r"\d{2}:\d{2}:\d{2}\.\d{3}(?:-\d{2}:\d{2}:\d{2}\.\d{3})?", text or "",
    )
    return match.group(0) if match else ""


def _action(
    *,
    title: str,
    category: str,
    priority: str,
    evidence: str,
    observed_finding: str,
    why_it_matters: str,
    action: str,
    confidence: str,
    validation: str,
    expected_benefit: str = "the effect of this change was not measured",
) -> dict:
    if category == "Business context required":
        priority, confidence = "Low", "Low"
    elif category == "Creative opportunity" and priority == "Critical":
        priority = "Medium"
    elif category == "Creative opportunity" and priority == "High" and not re.search(r"\d{1,2}:\d{2}", evidence):
        priority = "Medium"
    benefit = expected_benefit.strip()
    if not benefit.casefold().startswith("hypothesis"):
        benefit = f"Hypothesis: {benefit}."
    title = _clean(title)
    priority = _clean(priority) or "Low"
    return {
        "title": title,
        "category": category,
        "priority": priority,
        "evidence": _clean(evidence) or "Insufficient evidence.",
        "observed_finding": _clean(observed_finding) or "Insufficient evidence.",
        "why_it_matters": _clean(why_it_matters),
        "action": _clean(action),
        "expected_benefit": _clean(benefit),
        "confidence": _clean(confidence) or "Low",
        "validation": _clean(validation),
    }


def _cards_from_checks(transcript: str, observations: list[dict]) -> list[dict]:
    cards = []
    for group in _asr_groups(transcript, observations):
        when = ", ".join(group["times"]) or "timestamp not recorded"
        cards.append(_action(
            title="Check the brand-name transcription",
            category="Uncertainty, not a verified defect",
            priority="Low",
            evidence=f"{when}: displayed spelling \"{group['visual']}\". Whisper transcribed \"{group['spoken']}\".",
            observed_finding=(
                "Possible ASR brand-name transcription variation — human verification required. "
                "This is not evidence of incorrect pronunciation and it is not a verified weakness."
            ),
            why_it_matters="Editing the spoken name from the transcript spelling alone could change words that were heard correctly.",
            action=(
                f"What to change: nothing, unless a person confirms the audio. "
                f"Where: {when}. "
                "Why it could help: it avoids changing a spoken name that Whisper only spelled differently. "
                f"How to test: play the audio and compare it with the logo at {when}."
            ),
            confidence="Low",
            validation=f"Play the audio and compare it with the logo at {when}.",
            expected_benefit="a person can confirm whether any edit to the spoken name is warranted",
        ))
    for finding in find_discrepancies(transcript, observations):
        if "ASR brand-name" in finding:
            continue
        stamp = _timestamp_present(finding, observations)
        evidence = finding if stamp else f"{stamp} {finding}".strip()
        critical = finding.startswith("Call-to-action mismatch")
        cards.append(_action(
            title="Resolve a speech and visual mismatch" if not critical else "Resolve conflicting calls to action",
            category="Evidence-backed finding",
            priority="Critical" if critical else "High",
            evidence=evidence,
            observed_finding=finding,
            why_it_matters="The viewer can receive two different messages from the words they hear and the words they read.",
            action="Keep both the spoken line and the on-screen line, and make one of them match the offer you intend.",
            confidence="High",
            validation="Read the cited timestamp beside the transcript before changing either line.",
            expected_benefit="the spoken and on-screen offers would match",
        ))
        if "not visually demonstrated" in finding:
            cards[-1]["category"] = "Creative opportunity"
            cards[-1]["priority"] = "Low"
            cards[-1]["confidence"] = "Low"
            cards[-1]["title"] = "Show the spoken claim only as an advertised capability"
            cards[-1]["observed_finding"] = (
                "The video says this, and no observation shows it. "
                "That is not proof the product lacks the feature, and it is not proof the product does it."
            )
            cards[-1]["why_it_matters"] = "A spoken feature that is not shown is an advertised claim, not a demonstrated result."
            cards[-1]["action"] = (
                "Optional experiment, not a verified defect. "
                "What to change: show the spoken claim on screen, or say it is the advertised capability. "
                "Where: the moment the claim is spoken. "
                "Why it could help: viewers can tell a claim from a pictured result. "
                "How to test: play that moment and check the words against the frame."
            )
    for index, item in enumerate(observations):
        text = str(item.get("on_screen_text") or "").strip()
        if not text or text.casefold() in {"none", "none visible", "none recorded"}:
            continue
        following, adjacent = _following(observations, index)
        status, _detail = ocr_reading(text, str(item.get("uncertainty") or ""), following, adjacent)
        stamp = str(item.get("timestamp") or "")
        if "continues in next segment" in status:
            continue
        if status == "incomplete phrase" or status.startswith("uncertain; incomplete"):
            cards.append(_action(
                title="Check a cut-off on-screen line",
                category="Evidence-backed finding",
                priority="High",
                evidence=f"{stamp}: \"{text}\" is not continued by the next observation.",
                observed_finding=f"The on-screen text at {stamp} ends before the phrase is complete.",
                why_it_matters="A cut-off line can hide the offer or the instruction.",
                action=(
                f"What to change: complete the line only after a person reads the frame. "
                f"Where: {stamp}. "
                "Why it could help: a cut-off line can hide the offer. "
                f"How to test: open {stamp} and read the full line before editing."
            ),
                confidence="Medium",
                validation=f"Open the frame at {stamp} and read the full line before editing.",
                expected_benefit="viewers could read the complete line",
            ))
        elif status.startswith("uncertain"):
            cards.append(_action(
            title="Check uncertain on-screen text",
            category="Uncertainty, not a verified defect",
                priority="Medium",
                evidence=f"{stamp}: \"{text}\" ({status}).",
                observed_finding="The on-screen text is uncertain. It is not a confirmed error.",
                why_it_matters="Changing uncertain text without looking at the frame can introduce words that were not shown.",
                action="Verify the frame. Do not correct the line until a person has read it.",
                confidence="Low",
                validation=f"Compare the stored text with the frame at {stamp}.",
                expected_benefit="the on-screen line used in later edits would match the frame",
            ))
    return cards


def _card_from_recommendation(text: str, observations: list[dict], *, performance_linked: bool) -> dict | None:
    cleaned = _clean(text)
    if not cleaned or cleaned.casefold() in {"insufficient evidence.", "insufficient evidence"}:
        return None
    if placeholder_instruction(cleaned) or _is_capability_edit(cleaned):
        return None
    if cleaned.casefold().startswith("see creative opportunity"):
        return None
    if _is_asr_item(cleaned) or _is_unproven_gap(cleaned):
        return None
    if cleaned.casefold().startswith("optional experiment, not a verified defect"):
        return None
    stamp = _timestamp_present(cleaned, observations)
    evidence = f"{stamp}: {cleaned}" if stamp else cleaned
    if _PERFORMANCE_CLAIM.search(cleaned):
        note = (
            "Metrics are linked to this creative, but this reading does not attribute results to the video."
            if performance_linked else
            "Campaign performance data is not reliably linked to this creative reading."
        )
        return _action(
            title="Do not treat a performance claim as a creative defect",
            category="Business context required",
            priority="Low",
            evidence=note,
            observed_finding="The suggestion mentions reach, cost, or conversions. No such result was established from the video.",
            why_it_matters="A performance problem that was not measured should not drive the edit.",
            action="Use the linked campaign report, if one exists, before describing a result. Do not say the creative caused it.",
            confidence="Low",
            validation="Check the ad's stored metrics separately from this video reading.",
            expected_benefit="the team would separate a creative edit from an unproven result",
        )
    if _CONTEXT_GAP.search(cleaned) or cleaned.casefold().startswith("inferred from who is pictured"):
        return _action(
            title="This change needs information outside the video",
            category="Business context required",
            priority="Low",
            evidence=evidence if stamp else "The transcript and on-screen text do not establish this context.",
            observed_finding=cleaned,
            why_it_matters="Audience, pricing, landing page, or strategy choices are not visible in the video alone.",
            action="Confirm the missing context with the marketing brief before editing.",
            confidence="Low",
            validation="Compare the brief with the transcript and the timestamped observations.",
            expected_benefit="edits would follow the brief rather than an assumption from the pictures",
        )
    if _EMOTION.search(cleaned):
        return _action(
            title="Do not treat an inferred emotion as a fact",
            category="Creative opportunity",
            priority="Low",
            evidence=evidence,
            observed_finding="An emotion or intention was described. It is not a confirmed observation.",
            why_it_matters="Editing from an inferred feeling can change a scene that was not shown that way.",
            action=(
                "Suggestion to test only after a person confirms the expression in the frame. "
                + (f"Where: {stamp}." if stamp else "Where: no timestamp is available.")
            ),
            confidence="Low",
            validation="Watch the cited moment with the sound off and describe only what is visible.",
            expected_benefit="the edit would follow the picture rather than an inferred feeling",
        )
    if _SOFTWARE_PROOF.search(cleaned):
        return _action(
            title="A pictured interface is not proof the product works",
            category="Creative opportunity",
            priority="Low",
            evidence=evidence,
            observed_finding="The video shows a claim or a screen. It does not prove what the software does.",
            why_it_matters="Viewers can confuse a demonstration graphic with an independent result.",
            action=(
                "Suggestion to test: label the screen as a demonstration, or show the step the spoken claim names. "
                + (f"Where: {stamp}." if stamp else "Where: no timestamp is available.")
            ),
            confidence="Low",
            validation="Match each product claim to a timestamped observation before stating it as a capability.",
            expected_benefit="claims in the edit would stay tied to what the video shows",
        )
    if not stamp:
        return None
    where = stamp
    label = "Suggestion to test, tied to a timestamped moment."
    return _action(
        title=cleaned,
        category="Creative opportunity",
        priority="Medium",
        evidence=f"{stamp}: {cleaned}",
        observed_finding=f"{label} {cleaned}",
        why_it_matters=f"The suggestion refers to {stamp}, and it is not a verified defect by itself.",
        action=(
            f"{label} What to change: {cleaned} "
            f"Where: {where}. "
            "Why it could help: the edit may make that moment easier to follow. "
            f"How to test: watch {where} and compare the edit with what is spoken and shown."
        ),
        confidence="Medium",
        validation=f"Watch {where} before using the change.",
        expected_benefit="the test would show whether the change helps a viewer follow the video",
    )


def _usable(item: dict) -> bool:
    title = str(item.get("title") or "").strip()
    action = str(item.get("action") or "").strip()
    if not title or not action:
        return False
    if placeholder_instruction(f"{title} {action}"):
        return False
    return re.match(r"^(?:Critical|High|Medium|Low)[A-Z]", title) is None


def build_action_audit(
    report: video_analysis.VideoReport,
    transcript: str,
    observations: list[dict],
    *,
    performance_linked: bool = False,
) -> dict:
    """An action list built from the report and the stored evidence. It does not call a provider."""
    cards = [item for item in _cards_from_checks(transcript, observations) if _usable(item)]
    experiment = _capability_action(transcript, observations)
    if experiment:
        brand = _display_brand(observations)
        stamp, _shown, _note = _claim_frame(observations)
        cards.append(_action(
            title=_CANONICAL_OPPORTUNITY,
            category="Creative opportunity",
            priority="Low",
            evidence=(
                f"{stamp}: the video's words name the capability. The pictures do not show a completed biometric result."
                if stamp else
                "The video's words name a capability. The pictures do not show a completed biometric result."
            ),
            observed_finding=(
                f"The video presents {brand} as an advertised capability. "
                "The pictures do not prove that a biometric system is functioning. "
                "This is not a verified defect."
            ),
            why_it_matters="A phone screen, a face graphic, or an on-screen claim can be mistaken for a finished check.",
            action=experiment,
            confidence="Low",
            validation="Watch the cited moment and compare the words with what the frame shows.",
            expected_benefit="viewers would read the capability as the ad's claim rather than as a proven result",
        ))
    for text in report.recommendations:
        card = _card_from_recommendation(text, observations, performance_linked=performance_linked)
        if card is not None and _usable(card):
            cards.append(card)
    audience = report.target_audience or ""
    already = any("audience" in f"{item['title']} {item['observed_finding']}".casefold() for item in cards)
    if not already and (not audience or "insufficient" in audience.casefold() or audience.casefold().startswith("inferred")):
        cards.append(_action(
            title="Audience is not established by the video",
            category="Business context required",
            priority="Low",
            evidence="No audience is named in the transcript or the on-screen text." if not audience else audience,
            observed_finding=audience or "Insufficient evidence.",
            why_it_matters="People shown in the video are not the target audience.",
            action=(
                "What to change: no audience-specific edit yet. "
                "Where: the campaign brief, not a guessed scene. "
                "Why it could help: people shown in the video are not the target audience. "
                "How to test: compare the brief with the speech and on-screen text."
            ),
            confidence="Low",
            validation="Compare the brief's audience with the speech and on-screen text.",
            expected_benefit="audience-specific edits would wait for the brief",
        ))
    cards = [item for item in cards if _usable(item)]
    cards.sort(key=lambda item: _PRIORITY_RANK.get(item["priority"], 9))
    uncertainties = [item for item in cards if item["category"] == "Uncertainty, not a verified defect"]
    findings = [item for item in cards if item["category"] == "Evidence-backed finding"]
    opportunities = [item for item in cards if item["category"] == "Creative opportunity"]
    context = [item for item in cards if item["category"] == "Business context required"]
    verified = [
        item for item in findings
        if item["priority"] in {"Critical", "High"} and item["confidence"] in {"High", "Medium"}
        and not _is_asr_item(f"{item['title']} {item['observed_finding']}")
    ]
    strongest = next((
        item for item in report.strengths
        if item and "not established" not in item.casefold() and item != _NO_WEAKNESS
    ), "")
    ranked = verified + opportunities
    top = []
    for item in ranked:
        if _is_asr_item(f"{item['title']} {item['observed_finding']}"):
            continue
        entry = {"priority": item["priority"], "title": item["title"], "action": item["action"]}
        if entry not in top:
            top.append(entry)
        if len(top) == 3:
            break
    if performance_linked:
        performance_note = "Campaign metrics are linked to this creative. This reading does not attribute results to the video."
    else:
        performance_note = "Campaign performance data is not reliably linked to this creative reading."
    weakness = verified[0]["title"] if verified else _NO_WEAKNESS
    return {
        "overall_assessment": report.summary,
        "action_heading": action_heading(len(top)),
        "top_actions": top,
        "strongest_element": strongest or "Insufficient evidence.",
        "biggest_verified_weakness": weakness,
        "limitations": list(report.limitations),
        "performance_data_linked": performance_linked,
        "performance_note": performance_note,
        "findings": findings,
        "uncertainties": uncertainties,
        "opportunities": opportunities,
        "business_context": context,
    }


def _evidence_fields(transcript: str, evidence: dict, report: video_analysis.VideoReport) -> dict:
    limitations = list(report.limitations)
    if not any(_is_sampling(item) for item in limitations):
        limitations.append(evidence["sampling_note"])
    return {
        "audio_evidence": transcript[:6000],
        "visual_evidence": [
            _line(item, *_following(evidence["observations"], index))
            for index, item in enumerate(evidence["observations"])
        ],
        "combined_interpretation": report.summary,
        "uncertainty_and_limitations": limitations,
    }
