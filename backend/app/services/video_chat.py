"""One Groq chat completion for a question about a saved scan.

This does not transcribe speech, call TwelveLabs, or generate a new analysis report.
"""

import uuid

from ..db import SessionLocal
from . import groq_api


def complete(session_factory=SessionLocal, messages: list[dict] | None = None) -> str:
    """Ask the configured Groq chat model to answer from messages that already contain the evidence."""
    messages = messages or []
    with session_factory() as db:
        try:
            model = groq_api.model_name(db)
            client = groq_api.client(db).with_options(timeout=60.0)
        except groq_api.GroqConfigError as exc:
            raise RuntimeError(str(exc)) from exc
        request_id = f"chat-{uuid.uuid4().hex[:16]}"
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0,
                max_completion_tokens=3500,
                extra_body={"reasoning_effort": "none", "reasoning_format": "hidden"},
            )
        except Exception as exc:
            groq_api.record_usage(
                db, request_id=request_id, status="failed", model=model,
                input_tokens=None, output_tokens=None,
            )
            db.commit()
            raise RuntimeError(groq_api.describe_failure(exc, model)) from exc
        choice = (response.choices or [None])[0]
        text = ""
        if choice is not None and choice.message is not None:
            text = str(choice.message.content or "").strip()
        usage = getattr(response, "usage", None)
        groq_api.record_usage(
            db, request_id=request_id, status="succeeded", model=model,
            input_tokens=getattr(usage, "prompt_tokens", None),
            output_tokens=getattr(usage, "completion_tokens", None),
        )
        db.commit()
        return text
