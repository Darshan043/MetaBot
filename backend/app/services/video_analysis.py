"""Text-only Groq report helpers for the Whisper and TwelveLabs evidence pipeline."""

import json

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ..db import SessionLocal
from ..models import CreativeAnalysis
from . import groq_api

_TEXT_FIELDS = (
    "summary", "product_or_service", "target_audience", "main_message", "hook_description",
    "hook_effectiveness", "visual_analysis", "branding_analysis", "speech_analysis",
    "message_consistency", "cta_text", "cta_analysis",
)
_LIST_FIELDS = (
    "on_screen_text", "strengths", "weaknesses", "improvements", "recommendations", "limitations",
)
# The hybrid call asks Groq for this smaller object. Other report fields come from
# the stored transcript and observations after a valid response.
COMPACT_TEXT = ("summary", "speech_analysis")
COMPACT_LISTS = ("strengths", "weaknesses", "recommendations")
_EMPTY_SPEECH = "No speech was detected, so no spoken content was reviewed."
_EMPTY_LIMIT = "The transcript is empty. Spoken lines were not inferred."
_UNREADABLE = "Groq returned a response that could not be read."
class ReportError(RuntimeError):
    """A safe message. It never includes an API key or a raw provider error."""

    def __init__(self, message: str, retry_after: int | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class VideoReport(BaseModel):
    model_config = ConfigDict(extra="ignore")
    summary: str = ""
    product_or_service: str = ""
    target_audience: str = ""
    main_message: str = ""
    hook_description: str = ""
    hook_effectiveness: str = ""
    visual_analysis: str = ""
    on_screen_text: list[str] = Field(default_factory=list)
    branding_analysis: str = ""
    speech_analysis: str = ""
    message_consistency: str = ""
    cta_text: str = ""
    cta_analysis: str = ""
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    improvements: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    @field_validator(*_TEXT_FIELDS, mode="before")
    @classmethod
    def as_text(cls, value):
        if isinstance(value, list):
            value = " ".join(str(item) for item in value)
        return str(value or "").strip()[:1500]

    @field_validator(*_LIST_FIELDS, mode="before")
    @classmethod
    def as_list(cls, value):
        if value is None or value == "":
            return []
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list):
            return []
        items = []
        for item in value:
            text = str(item or "").strip()
            if text:
                items.append(text)
        return items


def parse_report(text: str) -> VideoReport:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ReportError(_UNREADABLE)
    try:
        payload = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        raise ReportError(_UNREADABLE) from None
    if not isinstance(payload, dict):
        raise ReportError(_UNREADABLE)
    required = (*_TEXT_FIELDS, *_LIST_FIELDS)
    if any(name not in payload or payload[name] is None for name in required):
        raise ReportError(_UNREADABLE)
    try:
        report = VideoReport.model_validate(payload)
    except ValidationError:
        raise ReportError(_UNREADABLE) from None
    if not report.summary:
        raise ReportError(_UNREADABLE)
    return report


def response_format(*, compact: bool = False) -> dict:
    """Strict JSON schema. qwen/qwen3.8-27b supports this shape, and Pydantic checks the report again.

    Compact mode is the hybrid call. It asks for the judgment fields only. The remaining
    report fields are filled from the stored transcript and observations after a valid object.
    """
    text_fields = COMPACT_TEXT if compact else _TEXT_FIELDS
    list_fields = COMPACT_LISTS if compact else _LIST_FIELDS
    properties = {}
    for name in text_fields:
        if compact:
            properties[name] = {"type": "string"}
        elif name == "summary":
            description = "One short sentence. This field cannot be empty."
            properties[name] = {"type": "string", "description": description}
        else:
            description = 'One short sentence. Use "Insufficient evidence." when this is not established.'
            properties[name] = {"type": "string", "description": description}
    for name in list_fields:
        if compact:
            properties[name] = {"type": "array", "items": {"type": "string"}}
        else:
            description = (
                'Every relevant item, with no eight-item cap. '
                'Use one item, "Insufficient evidence.", when nothing is established.'
            )
            properties[name] = {
                "type": "array", "description": description, "items": {"type": "string"},
            }
    required = [*text_fields, *list_fields]
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "video_creative_analysis",
            "strict": True,
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "properties": properties,
                "required": required,
            },
        },
    }


def preview_report() -> dict:
    """A thumbnail is on file. Do not describe scenes from a video that was never opened."""
    report = VideoReport(
        summary="Only a thumbnail preview is available, so this is not a full video analysis.",
        hook_description="Unclear. The opening of the video was not available.",
        hook_effectiveness="Unclear without the original video.",
        visual_analysis="Unclear. The video frames were not available.",
        speech_analysis="Speech was not reviewed because the original video is unavailable.",
        limitations=[
            "The original video is unavailable. This thumbnail is not a full video analysis. "
            "No scenes, motion, or speech were inferred.",
        ],
    )
    return {
        **report.model_dump(),
        "kind": "video",
        "preview_only": True,
        "transcript": "",
        "transcript_note": "The original video is unavailable, so speech was not transcribed.",
        "language": "",
    }


def _apply_empty_transcript(report: VideoReport, transcript: str) -> VideoReport:
    if transcript.strip():
        return report
    report.speech_analysis = _EMPTY_SPEECH
    if _EMPTY_LIMIT not in report.limitations:
        report.limitations.append(_EMPTY_LIMIT)
    return report


def _stored(db, asset_id: int, key: str) -> tuple[dict, str] | None:
    record = db.get(CreativeAnalysis, asset_id)
    if record is None:
        return None
    data = record.data or {}
    if data.get("content_key") == key and data.get("summary") and not data.get("preview_only"):
        return dict(data), record.model
    return None


def _counts(response) -> tuple[int | None, int | None]:
    usage = getattr(response, "usage", None)
    if isinstance(usage, dict):
        prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
    elif usage is None:
        return None, None
    else:
        prompt, completion = getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None)

    def count(value) -> int | None:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return None
        return value

    return count(prompt), count(completion)


def _response_text(response) -> str:
    choices = getattr(response, "choices", None) or []
    if not choices:
        return ""
    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None) if message is not None else None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            text = part.get("text") if isinstance(part, dict) else getattr(part, "text", None)
            if text:
                parts.append(str(text))
        return "\n".join(parts)
    return ""


def _response_id(response, fallback: str) -> str:
    value = getattr(response, "id", None)
    if isinstance(value, str) and value.strip():
        return value.strip()[:120]
    return fallback[:120]


def _save_usage(session_factory, **kwargs) -> None:
    with session_factory() as db:
        groq_api.record_usage(db, **kwargs)
        db.commit()


def _call(db, messages, complete, *, max_completion_tokens=1500, schema=None):
    if not isinstance(messages, list) or any(
        not isinstance(message, dict) or not isinstance(message.get("content"), str)
        for message in messages
    ):
        raise ReportError("Groq video reports accept text evidence only.")
    if complete is not None:
        return complete(messages)
    # One request. The client disables SDK retries. Instruct mode keeps the token budget for the JSON.
    client = groq_api.client(db).with_options(timeout=120.0)
    return client.chat.completions.create(
        model=groq_api.model_name(db),
        messages=messages,
        response_format=schema or response_format(),
        max_completion_tokens=max_completion_tokens,
        temperature=0,
        extra_body={"reasoning_effort": "none", "reasoning_format": "hidden"},
    )


def _speech(transcript: str, note: str, language: str, duration: float) -> dict:
    return {
        "duration_seconds": round(duration, 3),
        "transcript": transcript[:6000],
        "transcript_note": note,
        "language": language,
    }
