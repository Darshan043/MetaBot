"""Video creative analysis. Groq is mocked, so these tests make no network calls."""

import json
import logging
import subprocess
import uuid

import httpx
import pytest
from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    RateLimitError,
)
from PIL import Image

import imageio_ffmpeg

from app.models import AnalysisStage, ApiUsage, Asset, CreativeAnalysis
from app.services import analysis, storage, twelvelabs_video, video, video_analysis

KEY = "sk-test-fixture-key-not-real"


def make_video(path, seconds=2, audio=False):
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-y", "-f", "lavfi",
               "-i", f"testsrc=duration={seconds}:size=320x240:rate=8"]
    if audio:
        command += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}", "-shortest"]
    subprocess.run([*command, "-pix_fmt", "yuv420p", str(path)], check=True, capture_output=True)
    return path


def speech(_wav, _name):
    return {"language": "en", "text": "Book a demo", "segments": []}


def silent(_wav, _name):
    return {"language": "", "text": "", "segments": []}


def report_body(**overrides):
    data = {
        "summary": "A voice asks the viewer to book a demo.",
        "product_or_service": "Unclear",
        "target_audience": "Unclear",
        "main_message": "Book a demo.",
        "hook_description": "The opening frame is a test pattern.",
        "hook_effectiveness": "The product is not visible in the opening.",
        "visual_analysis": "The frames show a test pattern.",
        "on_screen_text": [],
        "branding_analysis": "No logo is clearly visible.",
        "speech_analysis": "The transcript asks the viewer to book a demo.",
        "message_consistency": "The spoken line is the only clear message.",
        "cta_text": "Book a demo",
        "cta_analysis": "The call to action is spoken, not shown.",
        "strengths": ["The request to book a demo is explicit."],
        "weaknesses": ["The opening frames do not show a product."],
        "improvements": ["Show the product in the first frame."],
        "recommendations": ["Open on the product, then say to book a demo."],
        "limitations": ["Small on-screen text may be unclear."],
    }
    data.update(overrides)
    return data


def report_json(**overrides):
    return json.dumps(report_body(**overrides))


def compact_report_json(**overrides):
    data = report_body()
    fields = (*video_analysis.COMPACT_TEXT, *video_analysis.COMPACT_LISTS)
    compact = {key: data[key] for key in fields}
    compact.update(overrides)
    return json.dumps(compact)


class _Response:
    def __init__(self, content, request_id="chatcmpl-video-test", prompt=1000, completion=500):
        self.id = request_id
        self.choices = [type("Choice", (), {"message": type("Message", (), {"content": content})()})()]
        self.usage = type("Usage", (), {
            "prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion,
        })()


def queue_video(db, *, audio=False, preview=False, seconds=2):
    token = uuid.uuid4().hex[:12]
    if preview:
        path = storage.stem_for("folders", token).with_suffix(".jpg")
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), "blue").save(path, "JPEG")
    else:
        path = storage.stem_for("folders", token).with_suffix(".mp4")
        path.parent.mkdir(parents=True, exist_ok=True)
        make_video(path, seconds=seconds, audio=audio)
    asset = Asset(platform="meta", external_id=f"video-{token}", kind="video", source="folder",
                  ref_code="FZ-0001", analysis_status="pending", preview_only=preview,
                  file_path=storage.relative(path))
    db.add(asset)
    db.commit()
    if not preview:
        db.add(AnalysisStage(
            asset_id=asset.id,
            file_sha256=twelvelabs_video.file_digest(path),
            stage=twelvelabs_video.STAGE,
            status="ready",
            model=twelvelabs_video.MODEL,
            content_key="visual-key",
            result={"observations": [{
                "timestamp": "00:00:01.000", "scene": "A test pattern.",
                "visible": "A test pattern.", "on_screen_text": "none visible",
                "branding": "none visible", "product_or_interface": "none visible",
                "transition": "none visible", "uncertainty": "Synthetic test fixture.",
            }], "limitations": "Synthetic fixture; no provider call."},
        ))
        db.commit()
    return asset


def _status_error(status, code):
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    response = httpx.Response(status, request=request, json={"error": {"code": code, "message": KEY}})
    return response


def test_groq_rejects_multimodal_messages_before_client(db):
    messages = [{"role": "user", "content": [
        {"type": "text", "text": "Evidence"},
        {"type": "image_url", "image_url": {"url": "https://example.invalid/frame.jpg"}},
    ]}]
    with pytest.raises(video_analysis.ReportError, match="text evidence only"):
        video_analysis._call(db, messages, complete=lambda _messages: pytest.fail("must not call Groq"))


def test_saved_speech_preserves_duration_precision_for_timestamp_bounds():
    saved = video_analysis._speech("Book a demo", "", "en", 1.2376)
    assert saved["duration_seconds"] == 1.238


def test_report_validation(db):
    parsed = video_analysis.parse_report(report_json())
    assert parsed.summary.startswith("A voice")
    assert parsed.recommendations == ["Open on the product, then say to book a demo."]
    coerced = video_analysis.parse_report(report_json(strengths="Show the product sooner."))
    assert coerced.strengths == ["Show the product sooner."]
    with pytest.raises(video_analysis.ReportError):
        video_analysis.parse_report("no json here")
    with pytest.raises(video_analysis.ReportError):
        video_analysis.parse_report(report_json(summary="  "))
    incomplete = json.loads(report_json())
    del incomplete["recommendations"]
    with pytest.raises(video_analysis.ReportError):
        video_analysis.parse_report(json.dumps(incomplete))
    incomplete["recommendations"] = None
    with pytest.raises(video_analysis.ReportError):
        video_analysis.parse_report(json.dumps(incomplete))
    omitted = json.loads(report_json())
    del omitted["limitations"]
    with pytest.raises(video_analysis.ReportError):
        video_analysis.parse_report(json.dumps(omitted))
    assert "miss" not in omitted
    populated = json.loads(report_json())
    populated["limitations"] = ["The observations are sampled."]
    parsed_full = video_analysis.parse_report(json.dumps(populated))
    assert parsed_full.limitations == ["The observations are sampled."]
    empty_values = json.loads(report_json())
    empty_values["cta_text"] = ""
    empty_values["strengths"] = []
    empty_values["weaknesses"] = None
    with pytest.raises(video_analysis.ReportError):
        video_analysis.parse_report(json.dumps(empty_values))
    empty_values["weaknesses"] = []
    accepted = video_analysis.parse_report(json.dumps(empty_values))
    assert accepted.cta_text == "" and accepted.strengths == [] and accepted.summary
    with pytest.raises(video_analysis.ReportError):
        video_analysis.parse_report("{not json")
    many = json.loads(report_json())
    many["on_screen_text"] = [f"Line {index} that stays intact" for index in range(9)]
    kept = video_analysis.parse_report(json.dumps(many))
    assert len(kept.on_screen_text) == 9
    assert kept.on_screen_text[8] == "Line 8 that stays intact"

    asset = queue_video(db)
    db.add(CreativeAnalysis(asset_id=asset.id, model="old", data={"summary": "Kept."}))
    db.commit()

    def complete(_messages):
        return _Response("[]", prompt=1000, completion=20)

    analysis.process_next(transcribe=speech, complete=complete)
    db.expire_all()
    saved = db.get(CreativeAnalysis, asset.id)
    assert saved.data["summary"] == "Kept."
    assert db.get(Asset, asset.id).analysis_error == "Groq returned a response that could not be read."
    row = db.query(ApiUsage).one()
    assert row.status == "failed" and row.provider == "groq" and row.input_tokens == 1000 and row.output_tokens == 20
    assert row.estimated_cost == 0.00088


def test_successful_report_is_saved(db):
    asset = queue_video(db, audio=True)
    seen = {}

    def complete(messages):
        seen["messages"] = messages
        return _Response(compact_report_json())

    analysis.process_next(transcribe=speech, complete=complete)
    db.expire_all()
    saved = db.get(CreativeAnalysis, asset.id)
    data = saved.data
    assert db.get(Asset, asset.id).analysis_status == "done"
    assert saved.model == "qwen/qwen3.8-27b"
    assert data["transcript"] == "Book a demo"
    assert data["hook_description"] == "See the opening observation in timestamped Visual evidence."
    assert data["recommendations"] == ["Open on the product, then say to book a demo."]
    assert data["preview_only"] is False and data["content_key"]
    text = seen["messages"][1]["content"]
    assert "Book a demo" in text
    assert isinstance(seen["messages"][1]["content"], str)
    assert "A test pattern" in seen["messages"][1]["content"]


def test_legacy_transcript_without_video_hash_is_retranscribed_then_bound(db):
    asset = queue_video(db, audio=True)
    db.add(CreativeAnalysis(asset_id=asset.id, model="old", data={
        "summary": "Kept.", "transcript": "Possibly stale transcript.", "duration_seconds": 2.0,
    }))
    db.commit()
    calls = []

    def transcribe(*args):
        calls.append("whisper")
        return speech(*args)

    analysis.process_next(transcribe=transcribe, complete=lambda _messages: _Response(compact_report_json()))
    db.expire_all()
    data = db.get(CreativeAnalysis, asset.id).data
    assert calls == ["whisper"]
    assert data["transcript"] == "Book a demo"
    assert data["transcript_sha256"] == twelvelabs_video.file_digest(storage.resolve(asset.file_path))


def test_video_change_during_transcription_stops_mixed_evidence(db, monkeypatch):
    asset = queue_video(db, audio=True)
    path = storage.resolve(asset.file_path)
    db.add(CreativeAnalysis(asset_id=asset.id, model="old", data={"summary": "Kept."}))
    db.commit()

    def changes_video(*_args):
        path.write_bytes(b"changed during transcription")
        return {"kind": "video", "duration_seconds": 2.0, "transcript": "New text",
                "transcript_note": "", "language": "en"}

    monkeypatch.setattr(analysis, "analyse_video", changes_video)
    analysis.process_next(complete=lambda _messages: pytest.fail("Groq must not receive mixed evidence"))
    db.expire_all()
    assert db.get(Asset, asset.id).analysis_status == "failed"
    assert "changed during transcription" in db.get(Asset, asset.id).analysis_error
    assert db.get(CreativeAnalysis, asset.id).data["summary"] == "Kept."
    assert db.query(ApiUsage).count() == 0


def test_usage_is_recorded(db):
    asset = queue_video(db, audio=True)
    analysis.process_next(transcribe=speech, complete=lambda _messages: _Response(compact_report_json()))
    db.expire_all()
    row = db.query(ApiUsage).one()
    assert row.status == "succeeded" and row.provider == "groq" and row.model == "qwen/qwen3.8-27b"
    assert row.asset_id == asset.id and row.request_id == "chatcmpl-video-test"
    assert row.input_tokens == 1000 and row.output_tokens == 500 and row.total_tokens == 1500
    assert row.estimated_cost == 0.0028 and row.currency == "USD"


def test_authentication_failure(db, caplog):
    asset = queue_video(db)
    db.add(CreativeAnalysis(asset_id=asset.id, model="old", data={"summary": "Kept."}))
    db.commit()
    response = _status_error(401, "invalid_api_key")

    def complete(_messages):
        raise AuthenticationError(f"Incorrect API key provided: {KEY}", response=response,
                                  body={"error": {"message": KEY}})

    analysis.process_next(transcribe=speech, complete=complete)
    db.expire_all()
    asset = db.get(Asset, asset.id)
    assert asset.analysis_status == "failed"
    assert asset.analysis_error == "The Groq API key was rejected."
    assert KEY not in asset.analysis_error and KEY not in caplog.text
    assert db.get(CreativeAnalysis, asset.id).data["summary"] == "Kept."
    row = db.query(ApiUsage).one()
    assert row.status == "failed" and row.input_tokens is None and KEY not in (row.request_id or "")


@pytest.mark.parametrize("raise_error,status,expected", [
    (lambda: RateLimitError("slow down", response=_status_error(429, "rate_limit_exceeded"),
                            body={"error": {"code": "rate_limit_exceeded", "message": KEY}}),
     "retry",
     "Groq rate limit reached. The request can be tried again later. Code: rate_limit_exceeded."),
    (lambda: RateLimitError("quota", response=_status_error(429, "insufficient_quota"),
                            body={"error": {"code": "insufficient_quota", "message": KEY}}),
     "failed",
     "Groq quota is exhausted. Code: insufficient_quota."),
    (lambda: APITimeoutError(httpx.Request("POST", "https://api.openai.com/v1/chat/completions")),
     "failed",
     "Groq did not respond in time."),
    (lambda: APIConnectionError(request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions")),
     "failed",
     "Groq could not be reached."),
    (lambda: InternalServerError(
        "temporary provider error",
        response=_status_error(503, "service_unavailable"),
        body={"error": {"code": "service_unavailable", "message": "try later"}},
    ), "failed", "Groq had a server error."),
])
def test_rate_limit_and_timeout(db, raise_error, status, expected):
    asset = queue_video(db)
    db.add(CreativeAnalysis(asset_id=asset.id, model="old", data={"summary": "Kept."}))
    db.commit()

    def complete(_messages):
        raise raise_error()

    analysis.process_next(transcribe=speech, complete=complete)
    db.expire_all()
    asset = db.get(Asset, asset.id)
    assert asset.analysis_status == status
    assert expected in asset.analysis_error
    if status == "retry":
        assert "Attempt 1 of 3." in asset.analysis_error and "Next try at" in asset.analysis_error
    else:
        assert asset.analysis_error.startswith(expected) and "Next try at" not in asset.analysis_error
    assert KEY not in asset.analysis_error
    assert db.get(CreativeAnalysis, asset.id).data["summary"] == "Kept."
    assert db.query(ApiUsage).one().status == "failed"


def test_sdk_token_limit_is_stored_and_the_report_is_kept(db, caplog):
    asset = queue_video(db)
    db.add(CreativeAnalysis(asset_id=asset.id, model="old", data={"summary": "Kept."}))
    db.commit()
    inner = {
        "message": "Rate limit reached for gpt-4.1-mini on tokens per min (TPM): Limit 200000, Used 200000.",
        "type": "tokens", "param": None, "code": "rate_limit_exceeded",
    }
    request = httpx.Request(
        "POST", "https://api.openai.com/v1/chat/completions", headers={"Authorization": f"Bearer {KEY}"},
    )
    response = httpx.Response(429, request=request, json={"error": inner}, headers={
        "retry-after": "2", "x-ratelimit-remaining-tokens": "0", "authorization": f"Bearer {KEY}",
    })
    failure = RateLimitError(f"Error code: 429 - {inner}", response=response, body=inner)
    calls = {"count": 0}

    def complete(_messages):
        calls["count"] += 1
        raise failure

    caplog.set_level(logging.DEBUG)
    analysis.process_next(transcribe=speech, complete=complete)
    db.expire_all()
    asset = db.get(Asset, asset.id)
    saved = db.get(CreativeAnalysis, asset.id)
    assert calls["count"] == 1
    assert asset.analysis_status == "retry"
    assert "Groq rate limit reached (tokens per minute)." in asset.analysis_error
    assert "Code: rate_limit_exceeded." in asset.analysis_error
    assert "Type: tokens." in asset.analysis_error
    assert "Retry-After: 2." in asset.analysis_error
    assert "x-ratelimit-remaining-tokens: 0." in asset.analysis_error
    assert "Attempt 1 of 3." in asset.analysis_error and "Next try at" in asset.analysis_error
    assert KEY not in asset.analysis_error
    assert "Bearer" not in asset.analysis_error and "Authorization" not in asset.analysis_error
    assert KEY not in caplog.text and "Bearer" not in caplog.text
    assert saved.model == "old" and saved.data["summary"] == "Kept."
    row = db.query(ApiUsage).one()
    assert row.status == "failed" and row.model == "qwen/qwen3.8-27b" and row.input_tokens is None


def test_invalid_request_keeps_the_report_and_names_the_status(db, caplog):
    asset = queue_video(db)
    db.add(CreativeAnalysis(asset_id=asset.id, model="old", data={"summary": "Kept."}))
    db.commit()
    inner = {
        "message": f"response_format json_schema is not supported. {KEY}",
        "type": "invalid_request_error", "code": "unsupported_parameter",
    }
    request = httpx.Request(
        "POST", "https://api.groq.com/openai/v1/chat/completions", headers={"Authorization": f"Bearer {KEY}"},
    )
    response = httpx.Response(400, request=request, json={"error": inner}, headers={
        "x-request-id": "req_keep_report", "authorization": f"Bearer {KEY}",
    })
    failure = BadRequestError(f"Error code: 400 - {KEY}", response=response, body=inner)

    def complete(_messages):
        raise failure

    caplog.set_level(logging.INFO)
    analysis.process_next(transcribe=speech, complete=complete)
    db.expire_all()
    asset = db.get(Asset, asset.id)
    assert asset.analysis_status == "failed"
    assert asset.analysis_error.startswith("Groq rejected the request. HTTP 400. Code: unsupported_parameter.")
    assert "json_schema is not supported" in asset.analysis_error
    assert KEY not in asset.analysis_error and "Bearer" not in asset.analysis_error
    assert db.get(CreativeAnalysis, asset.id).data["summary"] == "Kept."
    assert "provider=groq" in caplog.text and "status=400" in caplog.text
    assert "model=qwen/qwen3.8-27b" in caplog.text and "request_id=req_keep_report" in caplog.text
    assert KEY not in caplog.text and "Bearer" not in caplog.text
    assert db.query(ApiUsage).one().status == "failed"


def test_empty_transcript(db):
    asset = queue_video(db, audio=True)
    seen = {}

    def complete(messages):
        seen["text"] = messages[1]["content"]
        return _Response(compact_report_json(speech_analysis="Someone says hello."))

    analysis.process_next(transcribe=silent, complete=complete)
    db.expire_all()
    data = db.get(CreativeAnalysis, asset.id).data
    assert "No speech was detected" in seen["text"]
    assert data["transcript"] == ""
    assert data["speech_analysis"] == "No speech was detected, so no spoken content was reviewed."
    assert "The transcript is empty. Spoken lines were not inferred." in data["limitations"]
    assert "hello" not in data["speech_analysis"]


def test_preview_only_video(db):
    asset = queue_video(db, preview=True)

    def complete(_messages):
        raise AssertionError("A thumbnail must not be sent to Groq.")

    analysis.process_next(complete=complete)
    db.expire_all()
    saved = db.get(CreativeAnalysis, asset.id)
    data = saved.data
    assert db.get(Asset, asset.id).analysis_status == "done"
    assert saved.model == "preview only"
    assert data["preview_only"] is True and data["transcript"] == ""
    limitations = " ".join(data["limitations"]).lower()
    assert "thumbnail" in limitations and "not a full video" in limitations
    assert "scenes" in limitations
    assert db.query(ApiUsage).count() == 0


def test_failed_analysis_keeps_the_previous_report(db):
    asset = queue_video(db)
    db.add(CreativeAnalysis(asset_id=asset.id, model="old", data={"summary": "Kept.", "hook_description": "Old hook."}))
    db.commit()
    storage.resolve(asset.file_path).write_bytes(b"not a video")

    def complete(_messages):
        raise AssertionError("A corrupt video must not be sent to Groq.")

    analysis.process_next(transcribe=speech, complete=complete)
    db.expire_all()
    asset = db.get(Asset, asset.id)
    assert asset.analysis_status == "failed"
    assert db.get(CreativeAnalysis, asset.id).data["summary"] == "Kept."
    assert db.get(CreativeAnalysis, asset.id).data["hook_description"] == "Old hook."
    assert db.query(ApiUsage).count() == 0


def test_completed_analysis_is_not_sent_again(db):
    asset = queue_video(db, audio=True)
    calls = []

    def complete(messages):
        calls.append(messages)
        return _Response(compact_report_json(), request_id="chatcmpl-once")

    analysis.process_next(transcribe=speech, complete=complete)
    assert analysis.process_next(transcribe=speech, complete=complete) is None
    db.expire_all()
    assert len(calls) == 1
    assert db.get(Asset, asset.id).analysis_status == "done"
    assert db.query(AnalysisStage).filter_by(asset_id=asset.id, stage="twelvelabs").count() == 1
