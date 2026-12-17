"""Hybrid creative reports. Groq is mocked, so these tests make no provider calls."""

import json
import re
import subprocess
import uuid
from types import SimpleNamespace

import httpx
import imageio_ffmpeg
import pytest
from openai import BadRequestError, RateLimitError

from app.db import SessionLocal
from app.models import AnalysisStage, ApiUsage, Asset, CreativeAnalysis
from app.services import (
    analysis, config_store, hybrid_analysis, storage, twelvelabs_video, video_analysis,
)

PILOT = 172


def make_video(path, seconds=2, audio=False):
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-y", "-f", "lavfi",
               "-i", f"testsrc=duration={seconds}:size=320x240:rate=8"]
    if audio:
        command += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}", "-shortest"]
    subprocess.run([*command, "-pix_fmt", "yuv420p", str(path)], check=True, capture_output=True)
    return path


def speech(_wav, _name):
    return {"language": "en", "text": "Book a demo today.", "segments": []}


def observation(**overrides):
    item = {
        "timestamp": "00:00:01.000",
        "scene": "An office desk.",
        "visible": "A woman holds a clipboard.",
        "on_screen_text": "Book a demo",
        "branding": "none visible",
        "product_or_interface": "clipboard",
        "transition": "cut",
        "uncertainty": "none visible",
    }
    item.update(overrides)
    def full_timestamp(value):
        def one(part):
            part = part.strip()
            if re.fullmatch(r"\d{2}:\d{2}", part):
                return f"00:{part}.000"
            return part
        return "-".join(one(part) for part in str(value).split("-"))
    item["timestamp"] = full_timestamp(item["timestamp"])
    return item


def report_json(**overrides):
    data = {
        "summary": "Speech asks for a demo while a woman is shown holding a clipboard.",
        "product_or_service": "A demo booking.",
        "target_audience": "Evidence is insufficient to name an audience.",
        "main_message": "Book a demo.",
        "hook_description": "At 00:01 a woman is visible holding a clipboard.",
        "hook_effectiveness": "The opening states the request in speech.",
        "visual_analysis": "At 00:01 a woman holds a clipboard. Her job is not established.",
        "on_screen_text": ["Book a demo"],
        "branding_analysis": "No logo is recorded.",
        "speech_analysis": "The spoken line asks the viewer to book a demo today.",
        "message_consistency": "The spoken line and the on-screen text match.",
        "cta_text": "Book a demo",
        "cta_analysis": "The words appear in speech and on screen.",
        "strengths": ["The request is spoken clearly."],
        "weaknesses": [],
        "improvements": [],
        "recommendations": ["Show the product name at 00:01."],
        "limitations": ["The observations are sampled."],
    }
    data.update(overrides)
    return json.dumps(data)


def compact_report_json(**overrides):
    data = json.loads(report_json())
    fields = (*video_analysis.COMPACT_TEXT, *video_analysis.COMPACT_LISTS)
    compact = {key: data[key] for key in fields}
    compact["recommendations"] = ["Keep the offer clear and the next step specific."]
    compact.update(overrides)
    return json.dumps(compact)


class _Response:
    id = "chatcmpl-hybrid-test"

    def __init__(self, text, prompt=1000, completion=500, finish_reason=None):
        self.choices = [type("Choice", (), {
            "message": type("Message", (), {"content": text})(),
            "finish_reason": finish_reason,
        })()]
        self.usage = type("Usage", (), {"prompt_tokens": prompt, "completion_tokens": completion})()


def asset_file(db, asset_id, payload=b"hybrid-video-bytes"):
    token = uuid.uuid4().hex[:12]
    path = storage.stem_for("folders", token).with_suffix(".mp4")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    asset = Asset(
        id=asset_id, platform="meta", external_id=f"hybrid-{token}", kind="video", source="folder",
        ref_code="FZ-0001", analysis_status="done", file_path=storage.relative(path),
        headline="FaceViz", body="Verify attendance.", cta="Learn more",
    )
    db.add(asset)
    db.commit()
    return asset, path


def ready_stage(db, asset, path, observations=None, status="ready"):
    db.add(AnalysisStage(
        asset_id=asset.id, file_sha256=twelvelabs_video.file_digest(path), stage=twelvelabs_video.STAGE, status=status,
        remote_id="task-abc", model=twelvelabs_video.MODEL, content_key="visual-key",
        result={
            "phase": "analysis_poll",
            "observations": observations if observations is not None else [observation()],
            "limitations": "Sampled visual reading.",
            "sampling_note": hybrid_analysis._SAMPLING,
        },
        safe_error="",
    ))
    db.commit()


def configure_twelvelabs(db):
    config_store.put(db, "twelvelabs_api_key", "tlk-test-key-not-real")
    db.commit()


def spoken(text="Book a demo today."):
    return {"duration_seconds": 23.3, "transcript": text, "transcript_note": "", "language": "en"}


def test_ready_evidence_is_sent_without_frames(db):
    asset, path = asset_file(db, PILOT)
    observations = [observation(timestamp=f"00:00:0{second}.000") for second in range(1, 7)]
    ready_stage(db, asset, path, observations=observations)
    seen = {}

    def complete(messages):
        seen["messages"] = messages
        return _Response(compact_report_json())

    data, model = hybrid_analysis.review_with_evidence(path, spoken(), asset_id=PILOT, complete=complete)
    assert model == "qwen/qwen3.8-27b"
    assert data["evidence_source"] == "hybrid"
    assert data["audio_evidence"] == "Book a demo today."
    assert len(data["visual_evidence"]) == 6
    assert data["visual_evidence"][0].startswith("00:00:01.000\nObserved — on-screen text:")
    assert "Visual observation — visible: A woman holds a clipboard." in data["visual_evidence"][0]
    assert "Visual observation — scene: An office desk." in data["visual_evidence"][0]
    assert data["prompt_version"] == "hybrid-14"
    assert data["report_completed_at"]
    assert data["combined_interpretation"] == data["summary"]
    assert hybrid_analysis._SAMPLING in data["uncertainty_and_limitations"]
    user = seen["messages"][1]["content"]
    assert isinstance(user, str)
    assert "Book a demo today." in user
    assert "FaceViz" in user and "Learn more" in user
    assert all(f"00:00:0{second}.000" in user for second in range(1, 7))
    assert str(path) not in user
    system = seen["messages"][0]["content"]
    assert "Do not invent scenes, people, roles, emotions, intent" in system
    assert "do not repeat or invent timestamps" in system
    assert "image_url" not in user


def test_missing_twelvelabs_evidence_blocks_groq_reporting(db):
    asset, path = asset_file(db, PILOT)
    with pytest.raises(video_analysis.ReportError, match="valid TwelveLabs"):
        hybrid_analysis.review_with_evidence(path, spoken(), asset_id=PILOT)
    assert asset.id == PILOT


def test_missing_transcript_does_not_build_a_hybrid_report(db):
    asset, path = asset_file(db, PILOT)
    ready_stage(db, asset, path)
    with pytest.raises(video_analysis.ReportError, match="valid TwelveLabs"):
        hybrid_analysis.review_with_evidence(path, spoken(""), asset_id=PILOT, complete=lambda _messages: (_ for _ in ()).throw(AssertionError("called")))
    assert hybrid_analysis.load_evidence(SessionLocal, PILOT, path, spoken("")) is None


def test_invalid_timestamp_and_file_mismatch_are_rejected(db):
    asset, path = asset_file(db, PILOT)
    ready_stage(db, asset, path, observations=[observation(timestamp="later")])
    assert hybrid_analysis.load_evidence(SessionLocal, PILOT, path, spoken()) is None


def test_saved_timestamp_outside_the_measured_video_duration_is_rejected(db):
    asset, path = asset_file(db, PILOT)
    ready_stage(db, asset, path, observations=[observation(timestamp="00:24")])
    assert hybrid_analysis.load_evidence(SessionLocal, PILOT, path, spoken()) is None
    stage = db.query(AnalysisStage).one()
    stage.result = {**stage.result, "observations": [observation()]}
    stage.file_sha256 = "0" * 64
    db.commit()
    assert hybrid_analysis.load_evidence(SessionLocal, PILOT, path, spoken()) is None


def test_uncertain_ocr_is_labelled_in_the_prompt(db):
    asset, path = asset_file(db, PILOT)
    ready_stage(db, asset, path, observations=[observation(on_screen_text="Productivity ??")])
    evidence = hybrid_analysis.load_evidence(SessionLocal, PILOT, path, spoken())
    text = hybrid_analysis.build_messages(23.3, "Book a demo today.", "", evidence)[1]["content"]
    assert "Observed — on-screen text: Productivity ??" in text
    assert "ocr status: uncertain" in text
    assert "never guess unreadable text" in hybrid_analysis.SYSTEM


def test_prompt_requires_contradictions_to_be_stated(db):
    asset, path = asset_file(db, PILOT)
    ready_stage(db, asset, path, observations=[observation(on_screen_text="Trust the headcount")])
    evidence = hybrid_analysis.load_evidence(SessionLocal, PILOT, path, spoken("There is no headcount proof."))
    text = hybrid_analysis.build_messages(23.3, "There is no headcount proof.", "", evidence)[1]["content"]
    assert "There is no headcount proof." in text
    assert "Trust the headcount" in text
    assert "If sources conflict, report the discrepancy once." in hybrid_analysis.SYSTEM


def test_hybrid_request_can_finish_the_schema(db, monkeypatch):
    asset, path = asset_file(db, PILOT)
    ready_stage(db, asset, path)
    seen = {}

    def fake_call(_db, messages, complete, max_completion_tokens=1500, schema=None):
        seen["max"] = max_completion_tokens
        seen["user"] = messages[1]["content"]
        return complete(messages)

    monkeypatch.setattr(video_analysis, "_call", fake_call)
    data, _model = hybrid_analysis.review(
        path, spoken(), hybrid_analysis.load_evidence(SessionLocal, PILOT, path, spoken()),
        asset_id=PILOT, complete=lambda _messages: _Response(compact_report_json()),
    )
    assert seen["max"] == 980
    assert 850 <= hybrid_analysis.MAX_COMPLETION_TOKENS < 1000
    assert data["summary"]
    assert "Book a demo today." in seen["user"] and "00:00:01.000" in seen["user"]
    assert "Return one JSON object with these keys" not in seen["user"]
    assert "audio_evidence" not in seen["user"]
    assert "five fields only" in seen["user"]
    assert "one sentence each" in seen["user"]
    assert "strengths, weaknesses, and actionable recommendations" in seen["user"]
    assert "exact schema" in hybrid_analysis.SYSTEM
    assert "do not repeat or invent timestamps" in hybrid_analysis.SYSTEM
    assert "Do not invent scenes, people, roles" in hybrid_analysis.SYSTEM


def test_the_compact_request_keeps_every_report_field():
    schema = video_analysis.response_format()["json_schema"]["schema"]
    required = (
        "summary", "product_or_service", "target_audience", "main_message",
        "hook_description", "hook_effectiveness", "visual_analysis", "on_screen_text",
        "branding_analysis", "speech_analysis", "message_consistency", "cta_text",
        "cta_analysis", "strengths", "weaknesses", "improvements", "recommendations",
        "limitations",
    )
    assert set(schema["required"]) == set(required)
    assert set(schema["properties"]) == set(required)
    assert "miss" not in schema["required"]
    assert "action_audit" not in schema["properties"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["summary"]["type"] == "string"
    assert "cannot be empty" in schema["properties"]["summary"]["description"]
    assert "Insufficient evidence." in schema["properties"]["cta_text"]["description"]
    assert schema["properties"]["limitations"]["type"] == "array"
    assert "eight-item cap" in schema["properties"]["limitations"]["description"]
    compact = video_analysis.response_format(compact=True)["json_schema"]
    compact_schema = compact["schema"]
    provider_fields = ("summary", "speech_analysis", "strengths", "weaknesses", "recommendations")
    assert compact["strict"] is True
    assert set(compact_schema["required"]) == set(provider_fields)
    assert "on_screen_text" not in compact_schema["properties"]
    assert compact_schema["additionalProperties"] is False
    assert all("description" not in value for value in compact_schema["properties"].values())
    assert "maxItems" not in compact_schema["properties"]["recommendations"]
    assert "keep every recorded line" not in hybrid_analysis.SYSTEM
    assert hybrid_analysis.MAX_COMPLETION_TOKENS == 980
    assert "Insufficient evidence." not in hybrid_analysis.SYSTEM
    assert "about 800 tokens" not in hybrid_analysis.SYSTEM


def test_hybrid_review_asks_for_the_compact_schema(db, monkeypatch):
    asset, path = asset_file(db, PILOT)
    ready_stage(db, asset, path)
    seen = {}

    def capture(_db, messages, complete, *, max_completion_tokens=1500, schema=None):
        seen["schema"] = schema
        seen["max"] = max_completion_tokens
        return complete(messages)

    monkeypatch.setattr(video_analysis, "_call", capture)
    hybrid_analysis.review_with_evidence(
        path, spoken(), asset_id=PILOT, complete=lambda _messages: _Response(compact_report_json()),
    )
    assert seen["max"] == hybrid_analysis.MAX_COMPLETION_TOKENS
    sent = seen["schema"]["json_schema"]["schema"]["required"]
    assert "summary" in sent and "recommendations" in sent and "weaknesses" in sent
    assert "on_screen_text" not in sent
    assert seen["schema"]["json_schema"]["strict"] is True


def test_asset_274_style_saved_transcript_and_visual_evidence_remain_text_only(db):
    asset, path = asset_file(db, 274)
    make_video(path, audio=True)
    asset.analysis_status = "pending"
    transcript = "We verify attendance. Book a demo today."
    digest = twelvelabs_video.file_digest(path)
    segments = [{"start": 0.2, "end": 0.9, "text": "We verify attendance."}]
    db.add(CreativeAnalysis(
        asset_id=asset.id,
        model="whisper-local",
        data={
            "summary": "Existing report.",
            "content_key": "old",
            "transcript": transcript,
            "transcript_sha256": digest,
            "language": "en",
            "duration_seconds": 2.0,
            "transcript_segments": segments,
        },
    ))
    timestamps = (
        "00:00:00.100-00:00:00.200",
        "00:00:00.300-00:00:00.400",
        "00:00:00.500-00:00:00.600",
        "00:00:00.700-00:00:00.800",
        "00:00:01.000-00:00:01.100",
        "00:00:01.400-00:00:01.500",
    )
    ready_stage(
        db, asset, path,
        observations=[observation(timestamp=stamp) for stamp in timestamps],
    )
    db.commit()
    captured = {}

    def complete(messages):
        captured["messages"] = messages
        return _Response(compact_report_json())

    analysis.process_next(
        transcribe=lambda *_args: pytest.fail("The hash-matched Whisper transcript should be reused."),
        complete=complete,
    )
    db.expire_all()
    saved = db.get(CreativeAnalysis, asset.id).data
    user_message = captured["messages"][1]["content"]
    assert saved["transcript"] == transcript
    assert saved["transcript_sha256"] == digest
    assert saved["transcript_segments"] == segments
    assert len(saved["visual_evidence"]) == 6
    assert [item.splitlines()[0] for item in saved["visual_evidence"]] == list(timestamps)
    assert all(stamp in user_message for stamp in timestamps)
    assert transcript in user_message
    assert "Whisper segment times." not in user_message
    assert str(path) not in user_message
    assert "image_url" not in user_message and "video_url" not in user_message
    assert isinstance(captured["messages"][0]["content"], str)
    assert db.get(AnalysisStage, db.query(AnalysisStage).one().id).status == "ready"


def _pending_kept(db):
    asset, path = asset_file(db, PILOT)
    make_video(path, audio=True)
    asset.analysis_status = "pending"
    db.add(CreativeAnalysis(
        asset_id=PILOT, model="qwen/qwen3.8-27b",
        data={
            "summary": "Kept.", "content_key": "old",
            "transcript": "Book a demo today.", "language": "en", "duration_seconds": 23.3,
            "transcript_sha256": twelvelabs_video.file_digest(path),
        },
    ))
    db.commit()
    ready_stage(db, asset, path)
    return asset


def test_a_response_cut_off_at_the_token_ceiling_keeps_the_report(db):
    _pending_kept(db)

    def complete(_messages):
        return _Response(compact_report_json(), completion=980, finish_reason="length")

    def transcribe(*_args):
        raise AssertionError("stored transcript")

    analysis.process_next(transcribe=transcribe, complete=complete)
    db.expire_all()
    assert db.get(CreativeAnalysis, PILOT).data["summary"] == "Kept."
    assert db.get(CreativeAnalysis, PILOT).data["content_key"] == "old"
    assert db.get(Asset, PILOT).analysis_error == "The Groq response hit the token limit before the report was complete."
    assert db.query(ApiUsage).filter_by(provider="groq").one().status == "failed"
    assert db.query(AnalysisStage).one().status == "ready"


def test_output_token_rate_limit_preserves_the_report(db):
    _pending_kept(db)
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(429, request=request, headers={"x-request-id": "req_otpm"})
    failure = RateLimitError(
        "Rate limit reached",
        response=response,
        body={"error": {
            "message": "Limit 1000, Requested 1056.",
            "type": "tokens",
            "code": "rate_limit_exceeded",
        }},
    )

    analysis.process_next(
        transcribe=lambda *_args: (_ for _ in ()).throw(AssertionError("stored transcript")),
        complete=lambda _messages: (_ for _ in ()).throw(failure),
    )
    db.expire_all()
    asset = db.get(Asset, PILOT)
    assert asset.analysis_status == "retry"
    assert asset.analysis_error.startswith("Groq rate limit reached (tokens per minute).")
    assert "Code: rate_limit_exceeded." in asset.analysis_error
    assert "Type: tokens." in asset.analysis_error
    assert "Limit 1000, Requested 1056." in asset.analysis_error
    assert "Attempt 1 of 3." in asset.analysis_error
    assert "Next try at" in asset.analysis_error
    assert db.get(CreativeAnalysis, PILOT).data["summary"] == "Kept."
    assert db.query(ApiUsage).filter_by(provider="groq").one().status == "failed"
    assert db.query(ApiUsage).filter_by(provider="gemini").count() == 0
    assert db.query(AnalysisStage).one().remote_id == "task-abc"
    assert analysis.process_next(
        transcribe=lambda *_args: (_ for _ in ()).throw(AssertionError("stored transcript")),
        complete=lambda _messages: (_ for _ in ()).throw(AssertionError("not due")),
    ) is None
    assert analysis.release_due_retries() == []


def test_json_validation_failure_preserves_the_report_without_the_generation(db, caplog):
    asset, path = asset_file(db, PILOT)
    make_video(path, audio=True)
    asset.analysis_status = "pending"
    db.add(CreativeAnalysis(asset_id=PILOT, model="qwen/qwen3.8-27b", data={"summary": "Kept.", "content_key": "old"}))
    db.commit()
    ready_stage(db, asset, path)
    generation = "UNIQUE_FAILED_GENERATION " + ("spoken words " * 40) + "\"summary\": \"partial"
    body = {
        "message": "Failed to generate JSON. Please adjust your prompt. See 'failed_generation' for more details.",
        "type": "invalid_request_error",
        "code": "json_validate_failed",
        "failed_generation": generation,
    }
    request = httpx.Request(
        "POST", "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": "Bearer gsk_testfixturekeynotreal"},
    )
    response = httpx.Response(400, request=request, json={"error": body}, headers={"x-request-id": "req_json_failed"})
    failure = BadRequestError(f"Error code: 400 - {generation}", response=response, body=body)

    def complete(_messages):
        raise failure

    caplog.set_level("INFO")
    analysis.process_next(transcribe=speech, complete=complete)
    db.expire_all()
    asset = db.get(Asset, PILOT)
    assert asset.analysis_status == "failed"
    assert asset.analysis_error.startswith("Groq could not finish a valid JSON report. HTTP 400. Code: json_validate_failed.")
    assert "Failed to generate JSON." in asset.analysis_error
    assert "The JSON object ended before it was complete." in asset.analysis_error
    assert "format=json_schema strict=true" in caplog.text
    assert "generation_truncated=true" in caplog.text
    assert "request_id=req_json_failed" in caplog.text
    assert "finish_reason=-" in caplog.text
    assert "UNIQUE_FAILED_GENERATION" not in asset.analysis_error
    assert "UNIQUE_FAILED_GENERATION" not in caplog.text
    assert "gsk_testfixturekeynotreal" not in asset.analysis_error and "gsk_testfixturekeynotreal" not in caplog.text
    assert db.get(CreativeAnalysis, PILOT).data["summary"] == "Kept."


def test_schema_failure_for_a_truncated_required_word_keeps_the_report(db):
    asset, path = asset_file(db, PILOT)
    make_video(path, audio=True)
    asset.analysis_status = "pending"
    db.add(CreativeAnalysis(asset_id=PILOT, model="qwen/qwen3.8-27b", data={"summary": "Kept.", "content_key": "old"}))
    db.commit()
    ready_stage(db, asset, path)
    message = (
        "Generated JSON does not match the expected schema. Please adjust your prompt. "
        "See 'failed_generation' for more details. Error: jsonschema: '' does not validate "
        "with /required: miss"
    )
    body = {"message": message, "type": "invalid_request_error", "code": "json_validate_failed"}
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    failure = BadRequestError("Error code: 400", response=httpx.Response(400, request=request, json={"error": body}), body=body)

    def complete(_messages):
        raise failure

    analysis.process_next(transcribe=speech, complete=complete)
    db.expire_all()
    asset = db.get(Asset, PILOT)
    assert asset.analysis_status == "failed"
    assert "Missing required field: miss" not in asset.analysis_error
    assert "A required report field was omitted." in asset.analysis_error
    assert db.get(CreativeAnalysis, PILOT).data["summary"] == "Kept."


def test_incomplete_model_json_is_rejected_and_the_report_stays(db):
    asset, path = asset_file(db, PILOT)
    make_video(path, audio=True)
    asset.analysis_status = "pending"
    db.add(CreativeAnalysis(asset_id=PILOT, model="qwen/qwen3.8-27b", data={"summary": "Kept.", "content_key": "old"}))
    db.commit()
    ready_stage(db, asset, path)
    payload = json.loads(compact_report_json())
    del payload["recommendations"]

    analysis.process_next(transcribe=speech, complete=lambda _messages: _Response(json.dumps(payload)))
    db.expire_all()
    assert db.get(Asset, PILOT).analysis_status == "failed"
    assert db.get(Asset, PILOT).analysis_error == "Groq returned a response that could not be read."
    assert db.get(CreativeAnalysis, PILOT).data["summary"] == "Kept."
    assert db.query(ApiUsage).filter_by(provider="groq").one().status == "failed"


def test_oversized_provider_response_does_not_replace_the_saved_report(db):
    _pending_kept(db)
    oversized = '{"summary":"' + ("a" * hybrid_analysis.MAX_PROVIDER_RESPONSE_CHARS) + '"}'
    analysis.process_next(
        transcribe=lambda *_args: pytest.fail("The hash-matched Whisper transcript should be reused."),
        complete=lambda _messages: _Response(oversized),
    )
    db.expire_all()
    assert db.get(CreativeAnalysis, PILOT).data["summary"] == "Kept."
    assert db.get(Asset, PILOT).analysis_status == "failed"
    assert db.get(Asset, PILOT).analysis_error == "Groq returned a response that could not be read."
    assert db.query(ApiUsage).filter_by(provider="groq").one().status == "failed"


def test_groq_failure_preserves_the_existing_report(db):
    asset, path = asset_file(db, PILOT)
    video = make_video(path, audio=True)
    asset.analysis_status = "pending"
    db.add(CreativeAnalysis(asset_id=PILOT, model="qwen/qwen3.8-27b", data={"summary": "Kept.", "content_key": "old"}))
    db.commit()
    ready_stage(db, asset, path)

    def complete(_messages):
        raise RuntimeError("provider unavailable")

    analysis.process_next(transcribe=speech, complete=complete)
    db.expire_all()
    saved = db.get(CreativeAnalysis, PILOT)
    assert saved.data["summary"] == "Kept."
    assert db.get(Asset, PILOT).analysis_status == "failed"
    assert db.query(ApiUsage).filter_by(provider="groq").one().status == "failed"
    assert video.exists()


def test_the_same_evidence_is_not_sent_twice(db):
    asset, path = asset_file(db, PILOT)
    ready_stage(db, asset, path)
    calls = {"n": 0}

    def complete(_messages):
        calls["n"] += 1
        return _Response(compact_report_json())

    data, model = hybrid_analysis.review(path, spoken(), hybrid_analysis.load_evidence(SessionLocal, PILOT, path, spoken()), asset_id=PILOT, complete=complete)
    db.add(CreativeAnalysis(asset_id=PILOT, model=model, data=data))
    db.commit()
    again, _name = hybrid_analysis.review(
        path, spoken(), hybrid_analysis.load_evidence(SessionLocal, PILOT, path, spoken()),
        asset_id=PILOT, complete=lambda _messages: (_ for _ in ()).throw(AssertionError("second call")),
    )
    assert calls["n"] == 1
    assert again["content_key"] == data["content_key"]
    assert again["summary"] == data["summary"]


def test_asset_173_with_ready_evidence_uses_hybrid(db):
    asset, path = asset_file(db, 173)
    ready_stage(db, asset, path)
    seen = {}

    def complete(messages):
        seen["user"] = messages[1]["content"]
        return _Response(compact_report_json())

    data, _name = hybrid_analysis.review_with_evidence(path, spoken(), asset_id=173, complete=complete)
    assert data["evidence_source"] == "hybrid"
    assert data["audio_evidence"] == "Book a demo today."
    assert "image_url" not in seen["user"]
    assert "00:00:01.000" in seen["user"]


def test_asset_173_without_twelvelabs_evidence_is_not_reported(db):
    asset, path = asset_file(db, 173)
    with pytest.raises(video_analysis.ReportError, match="valid TwelveLabs"):
        hybrid_analysis.review_with_evidence(
            path, spoken(), asset_id=173, complete=lambda _messages: (_ for _ in ()).throw(AssertionError("Groq")),
        )
    assert db.query(AnalysisStage).count() == 0


def test_worker_saves_a_hybrid_report_for_the_pilot_only(db):
    _asset, path = asset_file(db, PILOT, payload=b"")
    path.unlink()
    make_video(path, audio=True)
    asset = db.get(Asset, PILOT)
    asset.analysis_status = "pending"
    db.commit()
    ready_stage(db, asset, path)
    seen = {}

    def complete(messages):
        seen["text"] = messages[1]["content"]
        return _Response(compact_report_json(), prompt=1000, completion=500)

    analysis.process_next(transcribe=speech, complete=complete)
    db.expire_all()
    saved = db.get(CreativeAnalysis, PILOT)
    assert saved.data["evidence_source"] == "hybrid"
    assert saved.data["transcript"] == "Book a demo today."
    assert "image_url" not in seen["text"]
    row = db.query(ApiUsage).filter_by(provider="groq").one()
    assert row.status == "succeeded" and row.input_tokens == 1000 and row.output_tokens == 500
    assert row.estimated_cost == 0.0028
    assert db.get(Asset, 173) is None


def _saved_report(db, asset_id, transcript="When you're managing hundreds of employees across sites."):
    asset = db.get(Asset, asset_id)
    path = storage.resolve(asset.file_path or "") if asset else None
    db.add(CreativeAnalysis(
        asset_id=asset_id, model="qwen/qwen3.8-27b",
        data={
            "summary": "Kept.", "content_key": "old", "transcript": transcript,
            "transcript_note": "", "language": "en", "duration_seconds": 68.4,
            "transcript_sha256": twelvelabs_video.file_digest(path) if path and path.is_file() else "",
        },
    ))
    db.commit()


def _poll_twelvelabs_until_ready(gateway, stage_id):
    for _ in range(3):
        twelvelabs_video.advance(gateway=gateway)
    gateway.task_status = "ready"
    twelvelabs_video.advance(gateway=gateway)
    analysis.reconcile_waiting()


def test_read_again_queues_twelvelabs_for_asset_173_and_keeps_the_report(db):
    asset, path = asset_file(db, 173)
    _saved_report(db, 173)
    configure_twelvelabs(db)
    analysis.request(db, asset)
    analysis.request(db, db.get(Asset, 173))
    analysis.process_next(
        transcribe=lambda *_args: (_ for _ in ()).throw(AssertionError("stored transcript")),
        complete=lambda _messages: (_ for _ in ()).throw(AssertionError("TwelveLabs is not ready")),
    )
    db.expire_all()
    asset = db.get(Asset, 173)
    assert asset.analysis_status == "waiting"
    assert asset.analysis_error == "Uploading the video to TwelveLabs."
    [stage] = db.query(AnalysisStage).all()
    assert stage.asset_id == 173 and stage.stage == "twelvelabs" and stage.status == "pending"
    assert stage.file_sha256 == twelvelabs_video.file_digest(path)
    assert db.get(CreativeAnalysis, 173).data["summary"] == "Kept."
    assert db.query(ApiUsage).count() == 0


def test_twelvelabs_polling_then_hybrid_uses_the_stored_transcript(db):
    from tests.test_twelvelabs_video import FakeTwelveLabs

    asset, _path = asset_file(db, 173)
    _saved_report(db, 173)
    configure_twelvelabs(db)
    analysis.request(db, asset)
    analysis.process_next(
        transcribe=lambda *_args: (_ for _ in ()).throw(AssertionError("stored transcript")),
        complete=lambda _messages: (_ for _ in ()).throw(AssertionError("TwelveLabs is not ready")),
    )
    gateway = FakeTwelveLabs()
    _poll_twelvelabs_until_ready(gateway, db.query(AnalysisStage).one().id)
    db.expire_all()
    assert gateway.uploads == 1 and gateway.analyses == 1 and gateway.fetches == 1
    assert db.query(AnalysisStage).one().status == "ready"
    assert db.get(Asset, 173).analysis_status == "hybrid"
    assert db.get(CreativeAnalysis, 173).data["summary"] == "Kept."
    twelvelabs_video.advance(gateway=gateway)
    assert gateway.uploads == 1 and gateway.analyses == 1 and gateway.fetches == 1

    seen = {}

    def complete(messages):
        seen["user"] = messages[1]["content"]
        return _Response(compact_report_json())

    def transcribe(*_args):
        raise AssertionError("stored transcript")

    analysis.process_next(transcribe=transcribe, complete=complete)
    db.expire_all()
    saved = db.get(CreativeAnalysis, 173).data
    assert saved["evidence_source"] == "hybrid"
    assert saved["transcript"] == "When you're managing hundreds of employees across sites."
    assert saved["audio_evidence"] == saved["transcript"]
    assert "00:00:01.000" in saved["visual_evidence"][0]
    assert "image_url" not in seen["user"]
    assert "hundreds of employees" in seen["user"]
    assert "Video duration: 68.4 seconds." in seen["user"]
    assert db.get(Asset, 173).analysis_status == "done"

    analysis.request(db, db.get(Asset, 173))
    analysis.process_next(
        transcribe=transcribe,
        complete=lambda _messages: (_ for _ in ()).throw(AssertionError("second call")),
    )
    db.expire_all()
    assert db.query(AnalysisStage).count() == 1
    assert db.query(ApiUsage).filter_by(provider="groq").count() == 1
    assert db.get(CreativeAnalysis, 173).data["evidence_source"] == "hybrid"


def test_twelvelabs_failure_keeps_the_existing_report(db):
    from tests.test_twelvelabs_video import FakeTwelveLabs, ProviderFailure

    asset, _path = asset_file(db, 173)
    _saved_report(db, 173)
    configure_twelvelabs(db)
    analysis.request(db, asset)
    analysis.process_next(
        transcribe=lambda *_args: (_ for _ in ()).throw(AssertionError("stored transcript")),
        complete=lambda _messages: (_ for _ in ()).throw(AssertionError("TwelveLabs failure tested below")),
    )
    gateway = FakeTwelveLabs()
    gateway.fail_analyse = ProviderFailure(400, {"message": "The video could not be read."})
    for _ in range(3):
        twelvelabs_video.advance(gateway=gateway)
    db.expire_all()
    assert gateway.uploads == 1 and gateway.analyses == 1
    assert db.query(AnalysisStage).one().status == "failed"
    assert db.get(Asset, 173).analysis_status == "failed"
    assert db.get(CreativeAnalysis, 173).data["summary"] == "Kept."
    assert "tlk-test-key" not in db.get(Asset, 173).analysis_error
    twelvelabs_video.advance(gateway=gateway)
    assert gateway.analyses == 1


def test_hybrid_failure_for_asset_173_keeps_the_existing_report(db):
    asset, path = asset_file(db, 173)
    _saved_report(db, 173)
    ready_stage(db, asset, path)
    asset.analysis_status = "pending"
    db.commit()

    def transcribe(*_args):
        raise AssertionError("stored transcript")

    analysis.process_next(transcribe=transcribe, complete=lambda _messages: (_ for _ in ()).throw(RuntimeError("provider unavailable")))
    db.expire_all()
    assert db.get(CreativeAnalysis, 173).data["summary"] == "Kept."
    assert db.get(Asset, 173).analysis_status == "failed"
    assert db.query(ApiUsage).filter_by(provider="groq").one().status == "failed"


def test_a_pending_video_without_twelvelabs_waits_instead_of_using_frames(db):
    asset, path = asset_file(db, 173)
    make_video(path, audio=True)
    asset.analysis_status = "pending"
    db.commit()
    configure_twelvelabs(db)
    _saved_report(db, 173)
    analysis.process_next(transcribe=speech, complete=lambda _messages: (_ for _ in ()).throw(AssertionError("hybrid")))
    db.expire_all()
    assert not hasattr(video_analysis, "review")
    stage = db.query(AnalysisStage).one()
    assert stage.asset_id == 173 and stage.status == "pending"
    assert db.get(Asset, 173).analysis_status == "waiting"
    assert db.get(CreativeAnalysis, 173).data["summary"] == "Kept."


def test_missing_twelvelabs_configuration_does_not_use_frames(db):
    asset, path = asset_file(db, 173)
    make_video(path, audio=True)
    _saved_report(db, 173)
    asset.analysis_status = "pending"
    db.commit()

    analysis.process_next(transcribe=speech, complete=lambda _messages: (_ for _ in ()).throw(AssertionError("hybrid")))
    db.expire_all()
    saved = db.get(Asset, 173)
    assert saved.analysis_status == "failed"
    assert saved.analysis_error == "TwelveLabs is not configured. Visual analysis cannot continue."
    assert db.query(AnalysisStage).count() == 0
    assert db.get(CreativeAnalysis, 173).data["summary"] == "Kept."
    assert path.exists()


def test_restart_resumes_the_twelvelabs_stage_without_a_new_upload(db):
    from tests.test_twelvelabs_video import FakeTwelveLabs

    asset, _path = asset_file(db, 173)
    _saved_report(db, 173)
    configure_twelvelabs(db)
    analysis.request(db, asset)
    analysis.process_next(
        transcribe=lambda *_args: (_ for _ in ()).throw(AssertionError("stored transcript")),
        complete=lambda _messages: (_ for _ in ()).throw(AssertionError("TwelveLabs is not ready")),
    )
    gateway = FakeTwelveLabs()
    for _ in range(3):
        twelvelabs_video.advance(gateway=gateway)
    saved = db.query(AnalysisStage).one()
    assert saved.remote_id == "task-1"
    saved.status = "running"
    db.commit()
    twelvelabs_video.release_interrupted(db)
    db.expire_all()
    assert db.query(AnalysisStage).one().status == "pending"
    assert db.get(Asset, 173).analysis_status == "waiting"
    assert db.get(CreativeAnalysis, 173).data["summary"] == "Kept."
    gateway.task_status = "ready"
    twelvelabs_video.advance(gateway=gateway)
    analysis.reconcile_waiting()
    db.expire_all()
    assert gateway.uploads == 1 and gateway.analyses == 1 and gateway.fetches == 1
    assert db.query(AnalysisStage).one().status == "ready"
    assert db.get(Asset, 173).analysis_status == "hybrid"
    assert db.get(CreativeAnalysis, 173).data["summary"] == "Kept."


def test_a_different_file_hash_is_not_treated_as_ready(db):
    asset, path = asset_file(db, 173)
    _saved_report(db, 173)
    ready_stage(db, asset, path)
    configure_twelvelabs(db)
    stage = db.query(AnalysisStage).one()
    stage.file_sha256 = "0" * 64
    db.commit()
    analysis.request(db, asset)
    analysis.process_next(
        transcribe=lambda *_args: (_ for _ in ()).throw(AssertionError("stored transcript")),
        complete=lambda _messages: (_ for _ in ()).throw(AssertionError("TwelveLabs is not ready")),
    )
    db.expire_all()
    assert db.get(Asset, 173).analysis_status == "waiting"
    assert db.get(CreativeAnalysis, 173).data["summary"] == "Kept."
    current = [row for row in db.query(AnalysisStage).all() if row.file_sha256 == twelvelabs_video.file_digest(path)]
    assert len(current) == 1 and current[0].status == "pending"
    assert hybrid_analysis.load_evidence(SessionLocal, 173, path, spoken()) is None


def _waiting_with_ready_gemini(db):
    asset, path = asset_file(db, 173)
    _saved_report(db, 173)
    ready_stage(db, asset, path)
    asset.analysis_status = "waiting"
    asset.analysis_error = "Waiting for visual evidence"
    db.commit()
    return asset, path


def test_ready_gemini_recovers_a_waiting_asset_without_another_gemini_call(db):
    _asset, _path = _waiting_with_ready_gemini(db)
    stage = db.query(AnalysisStage).one()
    stage.result = {**stage.result, "interaction_id": "interactions/already-done", "interaction_status": "completed"}
    remote_id = stage.remote_id
    db.commit()

    assert analysis.reconcile_waiting() == [173]
    assert analysis.reconcile_waiting() == []
    db.expire_all()
    assert db.get(Asset, 173).analysis_status == "hybrid"
    assert db.query(Asset).filter_by(analysis_status="pending").count() == 0
    assert db.query(AnalysisStage).one().status == "ready"
    assert db.query(AnalysisStage).one().remote_id == remote_id
    assert db.query(AnalysisStage).one().result["interaction_id"] == "interactions/already-done"
    assert db.query(AnalysisStage).one().result["interaction_status"] == "completed"
    assert db.get(CreativeAnalysis, 173).data["summary"] == "Kept."

    seen = {"n": 0}

    def complete(messages):
        seen["n"] += 1
        seen["user"] = messages[1]["content"]
        return _Response(compact_report_json())

    def transcribe(*_args):
        raise AssertionError("stored transcript")

    analysis.process_next(transcribe=transcribe, complete=complete)
    db.expire_all()
    saved = db.get(CreativeAnalysis, 173).data
    assert seen["n"] == 1 and "image_url" not in seen["user"]
    assert "hundreds of employees" in seen["user"] and "00:00:01.000" in seen["user"]
    assert saved["evidence_source"] == "hybrid"
    assert saved["transcript"].startswith("When you're managing hundreds")
    assert db.query(AnalysisStage).one().status == "ready"
    assert db.query(AnalysisStage).one().remote_id == remote_id
    assert db.query(ApiUsage).filter_by(provider="gemini").count() == 0
    assert db.query(ApiUsage).filter_by(provider="groq").count() == 1

    asset = db.get(Asset, 173)
    asset.analysis_status = "hybrid"
    db.commit()
    analysis.process_next(
        transcribe=transcribe,
        complete=lambda _messages: (_ for _ in ()).throw(AssertionError("second call")),
    )
    db.expire_all()
    assert db.query(ApiUsage).filter_by(provider="groq").count() == 1
    assert db.get(CreativeAnalysis, 173).data["evidence_source"] == "hybrid"


def test_asset_246_ready_gemini_without_transcript_resumes_whisper_then_groq(db):
    asset, path = asset_file(db, 246, payload=b"")
    path.unlink()
    make_video(path, audio=True)
    asset.analysis_status = "waiting"
    db.commit()
    ready_stage(db, asset, path)

    assert analysis.reconcile_waiting() == []
    db.expire_all()
    assert db.get(Asset, 246).analysis_status == "pending"

    order = []

    def transcribe(*args):
        order.append("whisper")
        return speech(*args)

    def complete(_messages):
        order.append("groq")
        return _Response(compact_report_json())

    analysis.process_next(transcribe=transcribe, complete=complete)
    db.expire_all()
    assert order == ["whisper", "groq"]
    assert db.get(Asset, 246).analysis_status == "done"
    saved = db.get(CreativeAnalysis, 246).data
    assert saved["transcript"] == "Book a demo today."
    assert saved["evidence_source"] == "hybrid"
    assert db.query(AnalysisStage).filter_by(asset_id=246).count() == 1
    assert db.query(AnalysisStage).filter_by(asset_id=246).one().status == "ready"


def test_explicit_analysis_request_queues_full_video_for_whisper_first(db):
    asset, _path = asset_file(db, 247)
    analysis.request(db, asset)
    db.expire_all()
    assert db.get(Asset, 247).analysis_status == "pending"
    assert db.query(AnalysisStage).filter_by(asset_id=247).count() == 0


def test_whisper_is_merged_without_replacing_an_existing_report(db):
    asset, path = asset_file(db, 248)
    db.add(CreativeAnalysis(asset_id=asset.id, model="groq", data={
        "summary": "Existing report", "prompt_version": "hybrid-11", "transcript": "",
    }))
    db.commit()
    analysis._remember_speech(SessionLocal, asset.id, {
        "duration_seconds": 12.345, "transcript": "New verified speech input.",
        "transcript_note": "", "language": "en",
    }, twelvelabs_video.file_digest(path))
    db.expire_all()
    data = db.get(CreativeAnalysis, asset.id).data
    assert data["summary"] == "Existing report" and data["prompt_version"] == "hybrid-11"
    assert data["transcript"] == "New verified speech input."
    assert data["duration_seconds"] == 12.345


def test_saved_transcript_is_reused_only_for_the_video_hash_it_matches(db):
    asset, path = asset_file(db, 248)
    digest = twelvelabs_video.file_digest(path)
    db.add(CreativeAnalysis(asset_id=asset.id, model="whisper", data={
        "transcript": "Transcript for this file.", "duration_seconds": 12.0,
        "transcript_sha256": digest,
    }))
    db.commit()
    assert analysis._stored_speech(SessionLocal, asset.id, path)["transcript"] == "Transcript for this file."
    path.write_bytes(b"replacement video bytes")
    assert analysis._stored_speech(SessionLocal, asset.id, path) is None


def test_recovery_runs_again_after_a_restart(db):
    _waiting_with_ready_gemini(db)
    stage = db.query(AnalysisStage).one()
    stage.result = {**stage.result, "interaction_id": "interactions/already-done"}
    db.commit()
    from app import worker

    assert worker.analysis.reconcile_waiting() == [173]
    db.expire_all()
    assert db.get(Asset, 173).analysis_status == "hybrid"
    stage = db.query(AnalysisStage).one()
    assert stage.status == "ready" and stage.result["phase"] == "analysis_poll"
    assert stage.result["interaction_id"] == "interactions/already-done"
    assert db.get(CreativeAnalysis, 173).data["summary"] == "Kept."
    assert db.query(ApiUsage).count() == 0
    asset = db.get(Asset, 173)
    asset.analysis_status = "analysing"
    db.commit()
    analysis.reset_interrupted(db)
    db.expire_all()
    assert db.get(Asset, 173).analysis_status == "hybrid"
    assert db.query(AnalysisStage).one().status == "ready"


def test_a_second_worker_cannot_claim_the_recovered_asset(db):
    _waiting_with_ready_gemini(db)
    assert analysis.reconcile_waiting() == [173]
    db.expire_all()
    first, _prior = analysis._claim_next(db)
    assert first is not None and first.id == 173
    assert analysis._claim_next(db) is None
    db.expire_all()
    assert db.get(Asset, 173).analysis_status == "analysing"
    assert db.query(AnalysisStage).one().status == "ready"


def test_worker_tick_reconciles_before_the_next_reading(monkeypatch):
    from app import worker

    order = []
    monkeypatch.setattr(worker.folders, "scan", lambda _db: order.append("scan"))
    monkeypatch.setattr(worker.twelvelabs_video, "release_stale", lambda _db: order.append("stale") or 0)
    monkeypatch.setattr(worker.analysis, "reconcile_waiting", lambda: order.append("reconcile") or [])
    monkeypatch.setattr(worker.analysis, "release_due_retries", lambda: order.append("retry") or [])

    def process_next():
        order.append("read")
        return None

    monkeypatch.setattr(worker.analysis, "process_next", process_next)
    monkeypatch.setattr(worker.twelvelabs_video, "advance", lambda: order.append("twelvelabs"))
    worker.creatives_tick()
    assert order == ["scan", "stale", "twelvelabs", "reconcile", "retry", "read"]


def test_recovered_hybrid_failure_keeps_the_previous_report(db):
    _waiting_with_ready_gemini(db)
    remote_id = db.query(AnalysisStage).one().remote_id
    analysis.reconcile_waiting()

    def transcribe(*_args):
        raise AssertionError("stored transcript")

    analysis.process_next(
        transcribe=transcribe,
        complete=lambda _messages: (_ for _ in ()).throw(RuntimeError("provider unavailable")),
    )
    db.expire_all()
    assert db.get(CreativeAnalysis, 173).data["summary"] == "Kept."
    assert db.get(CreativeAnalysis, 173).data["content_key"] == "old"
    assert db.get(Asset, 173).analysis_status == "failed"
    assert db.get(Asset, 173).analysis_error
    stage = db.query(AnalysisStage).one()
    assert stage.status == "ready" and stage.remote_id == remote_id
    assert db.query(ApiUsage).filter_by(provider="gemini").count() == 0
    assert db.query(ApiUsage).filter_by(provider="groq").one().status == "failed"


def test_a_due_retry_returns_to_the_queue_without_another_groq_call(db):
    from datetime import datetime

    _pending_kept(db)
    asset = db.get(Asset, PILOT)
    asset.analysis_status = "retry"
    asset.analysis_error = (
        "Groq rate limit reached. Waiting for the Groq limit to reset. "
        "Attempt 1 of 3. Next try at 2000-01-01T00:00:00Z"
    )
    db.commit()
    assert analysis.release_due_retries(now=datetime(1999, 1, 1)) == []
    db.expire_all()
    assert db.get(Asset, PILOT).analysis_status == "retry"
    assert analysis.release_due_retries(now=datetime(2000, 1, 1, 0, 0, 1)) == [PILOT]
    db.expire_all()
    assert db.get(Asset, PILOT).analysis_status == "hybrid"
    assert db.get(CreativeAnalysis, PILOT).data["summary"] == "Kept."
    assert db.query(ApiUsage).count() == 0


def test_the_third_temporary_groq_failure_stops(db):
    _pending_kept(db)
    asset = db.get(Asset, PILOT)
    asset.analysis_status = "hybrid"
    asset.analysis_error = "Attempt 2 of 3. Next try at 2000-01-01T00:00:00Z"
    db.commit()
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(429, request=request)
    failure = RateLimitError(
        "Rate limit reached",
        response=response,
        body={"error": {"message": "slow", "type": "tokens", "code": "rate_limit_exceeded"}},
    )
    analysis.process_next(
        transcribe=lambda *_args: (_ for _ in ()).throw(AssertionError("stored transcript")),
        complete=lambda _messages: (_ for _ in ()).throw(failure),
    )
    db.expire_all()
    asset = db.get(Asset, PILOT)
    assert asset.analysis_status == "failed"
    assert "Automatic retry has stopped after 3 attempts." in asset.analysis_error
    assert db.get(CreativeAnalysis, PILOT).data["summary"] == "Kept."
    assert db.query(ApiUsage).filter_by(provider="groq").one().status == "failed"


def test_a_second_process_cannot_take_the_worker_lock(tmp_path):
    from app import worker

    path = tmp_path / ".worker.lock"
    assert worker.acquire_worker_lock(path) is True
    assert worker.acquire_worker_lock(path) is False


def test_a_new_upload_waits_for_twelvelabs_then_groq_reads_text_only(db, monkeypatch):
    from tests.test_twelvelabs_video import FakeTwelveLabs

    asset, path = asset_file(db, 180, payload=b"")
    path.unlink()
    make_video(path, audio=True)
    asset.analysis_status = "pending"
    db.commit()
    configure_twelvelabs(db)
    seen = {}
    real_call = video_analysis._call

    def spy_call(*args, **kwargs):
        seen["max"] = kwargs.get("max_completion_tokens")
        return real_call(*args, **kwargs)

    monkeypatch.setattr(video_analysis, "_call", spy_call)

    def complete(messages):
        seen["user"] = messages[1]["content"]
        return _Response(compact_report_json(), completion=500)

    analysis.process_next(transcribe=speech, complete=complete)
    db.expire_all()
    assert "user" not in seen
    waiting = db.get(Asset, 180)
    assert waiting.analysis_status == "waiting"
    assert waiting.analysis_error == "Uploading the video to TwelveLabs."
    stage = db.query(AnalysisStage).one()
    assert stage.status == "pending" and stage.file_sha256 == twelvelabs_video.file_digest(path)
    assert db.get(CreativeAnalysis, 180).data["transcript"] == "Book a demo today."
    assert "summary" not in db.get(CreativeAnalysis, 180).data
    assert analysis.process_next(transcribe=speech, complete=complete) is None
    assert db.query(AnalysisStage).count() == 1

    gateway = FakeTwelveLabs()
    gateway.task_status = "ready"
    twelvelabs_video.advance(gateway=gateway)
    assert gateway.uploads == 1 and gateway.analyses == 0 and "user" not in seen
    for _ in range(3):
        twelvelabs_video.advance(gateway=gateway)
    analysis.reconcile_waiting()
    assert gateway.uploads == 1 and gateway.analyses == 1
    db.expire_all()
    assert db.get(Asset, 180).analysis_status == "hybrid"
    assert db.query(AnalysisStage).one().remote_id == "task-1"

    def transcribe(*_args):
        raise AssertionError("stored transcript")

    analysis.process_next(transcribe=transcribe, complete=complete)
    db.expire_all()
    saved = db.get(CreativeAnalysis, 180).data
    assert isinstance(seen["user"], str) and "image_url" not in seen["user"]
    assert "Book a demo today." in seen["user"] and "00:00:01.000" in seen["user"]
    assert saved["evidence_source"] == "hybrid" and saved["audio_evidence"] == "Book a demo today."
    assert saved["visual_evidence"] and "00:00:01.000" in saved["visual_evidence"][0]
    assert seen["max"] == 980
    assert db.get(Asset, 180).analysis_status == "done"
    assert db.query(ApiUsage).filter_by(provider="groq").one().status == "succeeded"
    assert db.query(AnalysisStage).count() == 1


def test_a_restart_does_not_upload_or_queue_the_new_video_again(db):
    from tests.test_twelvelabs_video import FakeTwelveLabs

    asset, path = asset_file(db, 181, payload=b"")
    path.unlink()
    make_video(path, audio=True)
    asset.analysis_status = "pending"
    db.commit()
    configure_twelvelabs(db)
    analysis.process_next(transcribe=speech, complete=lambda _messages: (_ for _ in ()).throw(AssertionError("groq")))
    gateway = FakeTwelveLabs()
    twelvelabs_video.advance(gateway=gateway)
    stage = db.query(AnalysisStage).one()
    stage.status = "running"
    db.commit()
    twelvelabs_video.release_interrupted(db)
    db.expire_all()
    saved = db.query(AnalysisStage).one()
    assert saved.status == "pending" and saved.result["asset_id"] == "asset-1"
    twelvelabs_video.advance(gateway=gateway)
    assert gateway.uploads == 1 and gateway.analyses == 0
    assert db.query(AnalysisStage).count() == 1
    db.get(Asset, 181).analysis_status = "pending"
    db.commit()
    analysis.process_next(transcribe=lambda *_args: (_ for _ in ()).throw(AssertionError("stored transcript")),
                          complete=lambda _messages: (_ for _ in ()).throw(AssertionError("groq")))
    db.expire_all()
    assert db.query(AnalysisStage).count() == 1
    assert db.get(Asset, 181).analysis_status == "waiting"


def test_a_twelvelabs_failure_does_not_write_a_frame_report(db, monkeypatch):
    from tests.test_twelvelabs_video import FakeTwelveLabs, ProviderFailure

    asset, path = asset_file(db, 182, payload=b"")
    path.unlink()
    make_video(path, audio=True)
    asset.analysis_status = "pending"
    db.commit()
    configure_twelvelabs(db)
    _saved_report(db, 182)
    assert not hasattr(video_analysis, "review")
    analysis.process_next(transcribe=speech, complete=lambda _messages: (_ for _ in ()).throw(AssertionError("groq")))
    db.expire_all()
    assert db.get(Asset, 182).analysis_status == "waiting"
    assert db.get(CreativeAnalysis, 182).data["summary"] == "Kept."
    gateway = FakeTwelveLabs()
    gateway.fail_upload = ProviderFailure(400, {"message": "TwelveLabs could not accept the video."})
    twelvelabs_video.advance(gateway=gateway)
    db.expire_all()
    failed = db.get(Asset, 182)
    assert failed.analysis_status == "failed"
    assert failed.analysis_error
    assert "frames" not in failed.analysis_error.casefold()
    assert db.get(CreativeAnalysis, 182).data["summary"] == "Kept."
    assert db.query(ApiUsage).filter_by(provider="groq").count() == 0
    assert db.query(AnalysisStage).one().status == "failed"


def test_a_preview_upload_does_not_enter_the_hybrid_pipeline(db):
    from tests.test_video_analysis import queue_video

    asset = queue_video(db, preview=True)
    analysis.process_next(complete=lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("groq")))
    db.expire_all()
    assert db.get(Asset, asset.id).analysis_status == "done"
    assert db.get(CreativeAnalysis, asset.id).data["preview_only"] is True
    assert db.query(AnalysisStage).count() == 0
    assert db.query(ApiUsage).count() == 0


def test_the_worker_tick_routes_a_fresh_video_like_asset_248_to_twelvelabs_first(db, monkeypatch):
    """A pending full video without visual evidence must not reach the frame reader."""
    import inspect

    from app import worker
    from tests.test_twelvelabs_video import FakeTwelveLabs
    from tests.test_video_analysis import queue_video

    source = inspect.getsource(worker.creatives_tick)
    assert "process_next()" in source
    assert "process_frame" not in source and "gemini_video" not in source

    asset = queue_video(db, audio=True)
    db.query(AnalysisStage).filter_by(asset_id=asset.id).delete()
    db.commit()
    path = storage.resolve(asset.file_path)
    configure_twelvelabs(db)
    monkeypatch.setattr(worker.folders, "scan", lambda _db: None)
    monkeypatch.setattr(analysis, "analyse_video", lambda _path, _model, _transcribe: {
        "kind": "video", "duration_seconds": 32.4, "transcript": "Book a demo today.",
        "transcript_note": "", "language": "en",
    })
    assert not hasattr(video_analysis, "review")
    seen = {}

    def groq_call(_db, messages, complete=None, max_completion_tokens=1500, schema=None):
        seen["messages"] = messages
        seen["max"] = max_completion_tokens
        return _Response(compact_report_json(), completion=400)

    monkeypatch.setattr(video_analysis, "_call", groq_call)
    gateway = FakeTwelveLabs()
    gateway.task_status = "ready"
    real_advance = twelvelabs_video.advance
    monkeypatch.setattr(worker.twelvelabs_video, "advance", lambda: real_advance(gateway=gateway))

    worker.creatives_tick()
    db.expire_all()
    assert "messages" not in seen
    assert db.get(Asset, asset.id).analysis_status == "waiting"
    stage = db.query(AnalysisStage).one()
    assert stage.asset_id == asset.id and stage.file_sha256 == twelvelabs_video.file_digest(path)
    assert gateway.uploads == 0

    for _ in range(6):
        worker.creatives_tick()
        db.expire_all()
        if "messages" in seen:
            break

    user = seen["messages"][1]["content"]
    assert isinstance(user, str) and "image_url" not in user
    assert "Book a demo today." in user and "00:00:01.000" in user
    assert seen["max"] == 980
    assert gateway.uploads == 1 and gateway.asset_reads == 1 and gateway.analyses == 1
    saved = db.get(CreativeAnalysis, asset.id).data
    assert saved["evidence_source"] == "hybrid"
    assert saved["prompt_version"] == hybrid_analysis.PROMPT_VERSION
    assert saved["audio_evidence"] == "Book a demo today." and saved["visual_evidence"]
    assert db.query(AnalysisStage).count() == 1
    worker.creatives_tick()
    assert gateway.uploads == 1 and gateway.analyses == 1


def test_another_worker_process_is_detected():
    import os

    from app import worker

    assert worker.foreign_worker_pids([
        (os.getpid(), "python -m app.worker"),
        (os.getppid(), "python -m app.worker"),
        (424242, "python -m uvicorn app.main:app"),
        (424243, r"C:\Python\python.exe -m app.worker"),
    ]) == [424243]


def test_facevis_speech_is_not_reported_as_agreeing_with_faceviz():
    observations = [observation(
        timestamp="00:00:22.000-00:00:28.000",
        branding="FACEVIZ logo",
        on_screen_text="FACEVIZ verifies real presence using biometric validation",
        uncertainty="none",
    )]
    transcript = "FaceVis verifies real presence using biometric validation."
    findings = hybrid_analysis.find_discrepancies(transcript, observations)
    assert any(
        "Possible ASR brand-name transcription variation — human verification required." in item
        and "FaceVis" in item and "FACEVIZ" in item and "00:00:22.000-00:00:28.000" in item
        and "incorrect pronunciation" in item and "not evidence" in item
        for item in findings
    )
    assert not any("pronunciation mismatch" in item.casefold() for item in findings)
    assert not any("biometric" in item and "not visually demonstrated" in item for item in findings)
    report = video_analysis.VideoReport.model_validate(json.loads(report_json(
        message_consistency="Speech and on-screen text align and there is no significant disagreement.",
        target_audience="Supervisors and payroll managers.",
        product_or_service="FaceVis saves time and money.",
        recommendations=["Add a line that will increase conversions by saving time."],
        limitations=["Speech says FaceVis but the logo FACEVIZ means the pronunciation should be corrected."],
    )))
    hybrid_analysis._apply_evidence_checks(report, transcript, observations)
    assert "Possible ASR brand-name transcription variation — human verification required." in report.message_consistency
    assert report.message_consistency.count("Possible ASR brand-name transcription variation") == 1
    assert "no significant disagreement" not in report.message_consistency.casefold()
    assert not any("FACEVIZ" in item and "FaceVis" in item for item in report.limitations)
    assert report.target_audience.startswith("Inferred from who is pictured")
    assert report.product_or_service.startswith("Not established by the transcript or on-screen text")
    assert report.recommendations[0].startswith("Hypothesis, not a measured result")


def test_question_mark_and_unclear_have_separate_ocr_status():
    status, detail = hybrid_analysis.ocr_reading("Know Exactly Who Worked And Who Didn't?", "none")
    assert status == "as recorded" and detail == ""
    status, detail = hybrid_analysis.ocr_reading("Your Site Says Empty", "unclear")
    assert status == "uncertain" and "unclear" in detail
    status, detail = hybrid_analysis.ocr_reading("Part of the logo", "partially readable")
    assert status == "uncertain" and "partially readable" in detail
    status, _detail = hybrid_analysis.ocr_reading("Supervisors Approve The", "none")
    assert status == "incomplete phrase"
    status, _detail = hybrid_analysis.ocr_reading("Book a demo", "none")
    assert status == "as recorded"
    lines = hybrid_analysis.screen_lines([
        observation(timestamp=f"00:{index:02d}", on_screen_text=f"Line {index}") for index in range(9)
    ])
    assert len(lines) == 9
    assert lines[0].startswith("00:00:00.000 | Line 0 | ocr: as recorded")
    assert "Line 8" in lines[8]


def test_every_observation_field_is_sent_to_qwen(db):
    asset, path = asset_file(db, PILOT)
    ready_stage(db, asset, path, observations=[observation(
        scene="Top-down view of a desk.",
        visible="A woman holds a clipboard.",
        product_or_interface="Paper clipboard",
        on_screen_text="Know Exactly Who Worked And Who Didn't?",
        branding="FACEVIZ logo",
        transition="hard cut",
        uncertainty="unclear",
    )])
    evidence = hybrid_analysis.load_evidence(SessionLocal, PILOT, path, spoken("FaceVis checks the site."))
    text = hybrid_analysis.build_messages(23.3, "FaceVis checks the site.", "", evidence)[1]["content"]
    for label in (
        "Observed — on-screen text: Know Exactly Who Worked And Who Didn't?",
        "ocr status: uncertain",
        "Observed — branding: FACEVIZ logo",
        "Visual observation — scene: Top-down view of a desk.",
        "Visual observation — visible: A woman holds a clipboard.",
        "Visual observation — product or interface: Paper clipboard",
        "Visual observation — transition: hard cut",
        "Visual uncertainty note: unclear",
    ):
        assert label in text
    assert "Possible ASR brand-name transcription variation — human verification required." in text
    assert "It is not visual proof" in text


def test_an_older_prompt_version_is_not_reused_and_the_saved_report_stays(db):
    import hashlib

    asset, path = asset_file(db, PILOT)
    ready_stage(db, asset, path)
    evidence = hybrid_analysis.load_evidence(SessionLocal, PILOT, path, spoken())
    old_key = None
    for version in ("hybrid-6", "hybrid-7", "hybrid-8", "hybrid-9", "hybrid-10"):
        old_payload = json.dumps({
            "version": version,
            "model": "qwen/qwen3.8-27b",
            "transcript": "Book a demo today.",
            "duration": 23.3,
            "file_sha256": evidence["file_sha256"],
            "observations": evidence["observations"],
        }, separators=(",", ":"), sort_keys=True)
        key = hashlib.sha256(old_payload.encode()).hexdigest()
        assert key != hybrid_analysis.evidence_key("qwen/qwen3.8-27b", "Book a demo today.", 23.3, evidence)
        if version == "hybrid-7":
            old_key = key
    db.add(CreativeAnalysis(
        asset_id=PILOT, model="qwen/qwen3.8-27b",
        data={"summary": "Kept.", "content_key": old_key, "evidence_source": "hybrid", "prompt_version": "hybrid-7"},
    ))
    db.commit()
    called = {}

    def complete(_messages):
        called["yes"] = True
        return _Response(compact_report_json())

    data, _model = hybrid_analysis.review(
        path, spoken(), evidence, asset_id=PILOT, complete=complete,
    )
    assert called.get("yes") is True
    assert data["prompt_version"] == "hybrid-14"
    assert data["summary"] != "Kept."
    assert data["action_audit"]["performance_data_linked"] is False
    assert "not reliably linked" in data["action_audit"]["performance_note"]
    db.expire_all()
    stored = db.get(CreativeAnalysis, PILOT).data
    assert stored["summary"] == "Kept."
    assert stored["content_key"] == old_key
    assert "action_audit" not in stored


def test_adjacent_timestamps_continue_a_phrase_without_merging_them():
    continued = [
        observation(timestamp="00:00:22.000-00:00:28.000", on_screen_text="Know Exactly Who Worked And", branding="none visible"),
        observation(timestamp="00:00:28.000-00:00:30.000", on_screen_text="Who Didn't?", branding="none visible"),
    ]
    lines = hybrid_analysis.screen_lines(continued)
    assert len(lines) == 2
    assert lines[0].startswith("00:00:22.000-00:00:28.000 | Know Exactly Who Worked And |")
    assert "continues in next segment" in lines[0]
    assert "incomplete phrase" not in lines[0]
    assert lines[1].startswith("00:00:28.000-00:00:30.000 | Who Didn't? |")
    assert "00:00:22.000-00:00:28.000" not in lines[1]

    payroll = [
        observation(timestamp="00:00:14.000-00:00:16.000", on_screen_text="Supervisors Approve The", branding="none visible"),
        observation(
            timestamp="00:00:16.000-00:00:18.000",
            on_screen_text="PAYMENT STATUS COMPLETED And Payroll Processes The Numbers",
            branding="none visible",
        ),
    ]
    payroll_lines = hybrid_analysis.screen_lines(payroll)
    assert "continues in next segment" in payroll_lines[0]
    assert "Supervisors Approve The" in payroll_lines[0]
    assert payroll_lines[1].startswith("00:00:16.000-00:00:18.000 | PAYMENT STATUS COMPLETED")
    assert "00:00:14.000-00:00:16.000" not in payroll_lines[1]


def test_a_dangling_phrase_without_a_continuation_stays_incomplete():
    alone = hybrid_analysis.screen_lines([
        observation(timestamp="00:00:14.000-00:00:16.000", on_screen_text="Supervisors Approve The", branding="none visible"),
    ])
    assert "incomplete phrase" in alone[0]
    assert "continues in next segment" not in alone[0]
    later = hybrid_analysis.screen_lines([
        observation(timestamp="00:00:14.000-00:00:16.000", on_screen_text="Supervisors Approve The", branding="none visible"),
        observation(timestamp="00:00:40.000-00:00:42.000", on_screen_text="A later complete sentence.", branding="none visible"),
    ])
    assert "incomplete phrase" in later[0]
    assert "continues in next segment" not in later[0]
    assert later[1].startswith("00:00:40.000-00:00:42.000 | A later complete sentence.")


def test_the_same_brand_variation_is_reported_once():
    observations = [
        observation(timestamp="00:00:22.000-00:00:28.000", branding="FACEVIZ logo", on_screen_text="FACEVIZ"),
        observation(timestamp="00:00:31.000-00:00:33.000", branding="FACEVIZ logo", on_screen_text="FACEVIZ BOOK A DEMO"),
    ]
    findings = hybrid_analysis.find_discrepancies("FaceVis checks who was on site.", observations)
    brand = [item for item in findings if "ASR brand-name transcription variation" in item]
    assert len(brand) == 1
    assert "00:00:22.000-00:00:28.000" in brand[0] and "00:00:31.000-00:00:33.000" in brand[0]
    report = video_analysis.VideoReport.model_validate(json.loads(report_json(
        message_consistency="The spoken name FaceVis and the logo FACEVIZ disagree, so correct the pronunciation.",
        limitations=[
            "The observations are sampled.",
            "Possible ASR brand-name transcription variation — human verification required. Whisper transcribed \"FaceVis\".",
        ],
        recommendations=["Correct the spoken pronunciation from FaceVis to FACEVIZ."],
    )))
    hybrid_analysis._apply_evidence_checks(report, "FaceVis checks who was on site.", observations)
    assert report.message_consistency.count("Possible ASR brand-name transcription variation") == 1
    assert not any("ASR brand-name" in item or ("FaceVis" in item and "FACEVIZ" in item) for item in report.limitations)
    assert not any("pronunciat" in item.casefold() for item in report.recommendations + report.weaknesses + report.improvements)
    assert report.weaknesses == ["No verified weakness established."]
    evidence = {
        "observations": observations,
        "sampling_note": hybrid_analysis._SAMPLING,
    }
    stored = hybrid_analysis._evidence_fields("FaceVis checks who was on site.", evidence, report)
    assert stored["uncertainty_and_limitations"].count(
        "Possible ASR brand-name transcription variation — human verification required."
    ) == 0
    assert any("sampled" in item.casefold() for item in stored["uncertainty_and_limitations"])


def _audit(**overrides):
    return video_analysis.VideoReport.model_validate(json.loads(report_json(**overrides)))


def test_evidence_backed_findings_stay_separate_from_suggestions():
    observations = [observation(timestamp="00:00:05.000-00:00:09.000", on_screen_text="Payroll completed", branding="none visible")]
    report = _audit(
        target_audience="Site supervisors named in the spoken line.",
        recommendations=["Try a brighter opening colour."],
    )
    audit = hybrid_analysis.build_action_audit(
        report, "This is not Payroll.", observations, performance_linked=False,
    )
    finding_text = " ".join(item["observed_finding"] for item in audit["findings"])
    opportunity_text = " ".join(item["action"] for item in audit["opportunities"])
    assert "Content mismatch at 00:00:05.000-00:00:09.000" in finding_text
    assert "brighter opening colour" not in finding_text
    assert "Try a brighter opening colour" not in opportunity_text
    assert "no timestamped observation supports" not in opportunity_text
    mismatch = next(item for item in audit["findings"] if "Content mismatch" in item["observed_finding"])
    assert mismatch["priority"] == "High"
    assert mismatch["confidence"] == "High"
    assert "00:00:05.000-00:00:09.000" in mismatch["evidence"]


def test_unsupported_assumptions_are_not_high_priority():
    report = _audit(
        target_audience="People who buy the product.",
        recommendations=[
            "This creative caused poor CTR and wasted reach.",
            "She looks confused, so change the opening.",
            "The software verifies attendance, so say that it works.",
            "Define the target audience and the landing page before rewriting the offer.",
        ],
    )
    audit = hybrid_analysis.build_action_audit(report, "Book a demo today.", [observation()], performance_linked=False)
    titles = [item["title"] for item in audit["findings"]]
    assert "Do not treat a performance claim as a creative defect" not in titles
    performance = next(item for item in audit["business_context"] if "performance" in item["title"].casefold())
    assert performance["priority"] == "Low"
    assert performance["confidence"] == "Low"
    assert "No such result was established" in performance["observed_finding"]
    assert "caused poor CTR" not in performance["observed_finding"]
    emotion = next(item for item in audit["opportunities"] if "emotion" in item["title"].casefold())
    software = next(item for item in audit["opportunities"] if "pictured interface" in item["title"].casefold())
    assert emotion["priority"] == "Low" and "not a confirmed observation" in emotion["observed_finding"]
    assert software["priority"] == "Low" and "does not prove" in software["observed_finding"]
    context = next(item for item in audit["business_context"] if "outside the video" in item["title"])
    assert context["priority"] == "Low"
    assert all(item["priority"] != "High" for item in audit["opportunities"] + audit["business_context"])
    assert all(item["priority"] != "Critical" for item in audit["findings"] + audit["opportunities"] + audit["business_context"])


def test_missing_evidence_stays_explicit():
    report = _audit(summary="A short video.", strengths=[], weaknesses=[], recommendations=[], target_audience="")
    audit = hybrid_analysis.build_action_audit(report, "", [], performance_linked=False)
    assert audit["findings"] == []
    assert audit["opportunities"] == []
    assert audit["strongest_element"] == "Insufficient evidence."
    assert audit["biggest_verified_weakness"] == "No verified weakness established."
    assert audit["top_actions"] == []
    assert audit["business_context"][0]["observed_finding"] == "Insufficient evidence."
    assert audit["performance_data_linked"] is False


def test_action_timestamps_stay_with_the_original_lines():
    continued = [
        observation(timestamp="00:00:22.000-00:00:28.000", on_screen_text="Know Exactly Who Worked And", branding="FACEVIZ logo"),
        observation(timestamp="00:00:28.000-00:00:30.000", on_screen_text="Who Didn't?", branding="none visible"),
        observation(timestamp="00:00:31.000-00:00:33.000", on_screen_text="FACEVIZ BOOK A DEMO", branding="FACEVIZ logo"),
    ]
    dangling = [observation(timestamp="00:00:14.000-00:00:16.000", on_screen_text="Supervisors Approve The", branding="none visible")]
    report = _audit(recommendations=[], target_audience="Named in the transcript: the crew.")
    continued_audit = hybrid_analysis.build_action_audit(report, "FaceVis checks the site.", continued)
    brand = next(item for item in continued_audit["uncertainties"] if "brand-name" in item["title"].casefold() or "ASR" in item["observed_finding"])
    assert brand["category"] == "Uncertainty, not a verified defect"
    assert brand not in continued_audit["findings"]
    assert continued_audit["biggest_verified_weakness"] == "No verified weakness established."
    assert all("brand-name" not in item["title"].casefold() for item in continued_audit["top_actions"])
    assert "00:00:22.000-00:00:28.000" in brand["evidence"] and "00:00:31.000-00:00:33.000" in brand["evidence"]
    assert "FACEVIZ" in brand["evidence"] and "FaceVis" in brand["evidence"]
    assert brand["priority"] == "Low"
    assert not any("incomplete" in item["title"].casefold() for item in continued_audit["findings"])
    lines = hybrid_analysis.screen_lines(continued)
    assert lines[0].startswith("00:00:22.000-00:00:28.000 | Know Exactly Who Worked And |")
    assert "continues in next segment" in lines[0]
    dangling_audit = hybrid_analysis.build_action_audit(report, "The supervisors approve the sheet.", dangling)
    cut = next(item for item in dangling_audit["findings"] if "cut-off" in item["title"].casefold())
    assert "00:00:14.000-00:00:16.000" in cut["evidence"]
    assert "Supervisors Approve The" in cut["evidence"]
    assert cut["priority"] == "High"
    assert hybrid_analysis.screen_lines(dangling)[0].startswith("00:00:14.000-00:00:16.000 | Supervisors Approve The |")


def test_a_conflicting_call_to_action_is_critical_and_a_brief_gap_is_not():
    observations = [observation(timestamp="00:00:31.000-00:00:33.000", on_screen_text="Learn more", branding="none visible")]
    report = _audit(
        target_audience="Insufficient evidence.",
        recommendations=["Rewrite the pricing and the campaign objective."],
    )
    audit = hybrid_analysis.build_action_audit(report, "Book a demo today.", observations, performance_linked=False)
    conflict = next(item for item in audit["findings"] if item["priority"] == "Critical")
    assert "00:00:31.000-00:00:33.000" in conflict["evidence"]
    assert conflict["confidence"] == "High"
    brief = next(item for item in audit["business_context"] if "outside the video" in item["title"])
    assert brief["priority"] == "Low"
    assert brief["category"] == "Business context required"
    assert all(item["category"] != "Evidence-backed finding" for item in audit["business_context"])


def test_linked_metrics_still_do_not_become_a_performance_finding():
    report = _audit(recommendations=["Low ROAS was caused by this creative."], target_audience="The crew, named on screen.")
    audit = hybrid_analysis.build_action_audit(
        report, "Book a demo today.", [observation(on_screen_text="The crew")], performance_linked=True,
    )
    assert audit["performance_data_linked"] is True
    assert "does not attribute" in audit["performance_note"]
    assert audit["findings"] == []
    claim = audit["business_context"][0]
    assert claim["priority"] == "Low"
    assert "does not attribute" in claim["evidence"] or "Metrics are linked" in claim["evidence"]


def test_generated_fields_use_the_logo_spelling_and_the_transcript_stays():
    transcript = "FaceVis checks who was on site."
    observations = [
        observation(timestamp="00:00:22.000-00:00:28.000", branding="FACEVIZ logo", on_screen_text="FACEVIZ"),
        observation(timestamp="00:00:31.000-00:00:33.000", branding="FACEVIZ logo", on_screen_text="FACEVIZ"),
    ]
    report = _audit(
        summary="FaceVis helps the site.",
        speech_analysis="FaceVis is spoken.",
        recommendations=["Mention FaceVis in the opening."],
        target_audience="The crew, named in speech.",
    )
    hybrid_analysis._apply_evidence_checks(report, transcript, observations)
    assert report.summary == "FACEVIZ helps the site."
    assert report.speech_analysis == "FACEVIZ is spoken."
    assert report.recommendations[0] == "Mention FACEVIZ in the opening."
    assert transcript == "FaceVis checks who was on site."
    assert "FaceVis" in report.message_consistency and "FACEVIZ" in report.message_consistency
    assert "not evidence of incorrect pronunciation" in report.message_consistency


def test_asr_spelling_is_not_a_weakness_or_a_pronunciation_change():
    observations = [
        observation(timestamp="00:00:22.000-00:00:28.000", branding="FACEVIZ logo", on_screen_text="FACEVIZ"),
        observation(timestamp="00:00:31.000-00:00:33.000", branding="FACEVIZ logo", on_screen_text="FACEVIZ BOOK A DEMO"),
    ]
    transcript = "FaceVis checks who was on site."
    report = _audit(
        weaknesses=["The brand name pronunciation in the speech may not match the displayed spelling 'FACEVIZ'."],
        improvements=["Verify the brand name pronunciation against the displayed spelling 'FACEVIZ'."],
        recommendations=["Correct the spoken pronunciation from FaceVis to FACEVIZ."],
        limitations=[
            "The observations are sampled and do not represent a continuous frame-by-frame analysis.",
            "These observations are sampled. They are not a complete frame-by-frame record.",
        ],
        target_audience="The crew, named in speech.",
    )
    hybrid_analysis._apply_evidence_checks(report, transcript, observations)
    audit = hybrid_analysis.build_action_audit(report, transcript, observations)
    blob = " ".join(report.weaknesses + report.improvements + report.recommendations)
    assert "pronunciat" not in blob.casefold()
    assert report.weaknesses == ["No verified weakness established."]
    assert audit["biggest_verified_weakness"] == "No verified weakness established."
    assert audit["findings"] == []
    assert audit["uncertainties"]
    assert "not a verified weakness" in audit["uncertainties"][0]["observed_finding"]
    assert "Do not change" not in audit["uncertainties"][0]["title"]
    assert all("brand-name" not in item["title"].casefold() for item in audit["top_actions"])
    assert sum(1 for item in report.limitations if "sampled" in item.casefold() or "frame-by-frame" in item.casefold()) == 1


def test_advertised_capability_is_not_treated_as_product_proof():
    observations = [observation(
        timestamp="00:00:22.000-00:00:28.000",
        branding="FACEVIZ logo",
        on_screen_text="FACEVIZ verifies real presence using biometric and AI-based validation",
        visible="A worker looking at a smartphone screen.",
        product_or_interface="Mobile phone",
    )]
    transcript = "FaceVis uses biometric validation."
    report = _audit(
        summary="FACEVIZ verifies real presence with biometrics.",
        product_or_service="FACEVIZ, a biometric and AI-based attendance verification system.",
        main_message="FACEVIZ verifies real presence using biometric and AI-based validation.",
        weaknesses=["The specific AI-based validation features are not clearly demonstrated."],
        improvements=["Add more specific details about the biometric verification process to build trust."],
        recommendations=["Clarify the specific AI-based validation features shown in the product demonstration."],
        target_audience="The crew, named in speech.",
    )
    hybrid_analysis._apply_evidence_checks(report, transcript, observations)
    audit = hybrid_analysis.build_action_audit(report, transcript, observations)
    for text in (report.summary, report.product_or_service, report.main_message):
        assert text.startswith("The video presents FACEVIZ as")
    assert report.weaknesses == ["No verified weakness established."]
    experiment = next(item for item in audit["opportunities"] if "advertised capability" in item["title"].casefold())
    assert experiment["priority"] == "Low"
    assert "not prove" in experiment["observed_finding"] or "do not prove" in experiment["observed_finding"]
    assert "phone screen" in experiment["action"].casefold() or "phone screen" in experiment["why_it_matters"].casefold()
    assert "00:00:22.000-00:00:28.000" in experiment["action"]
    assert "What to change" in experiment["action"] and "How to test" in experiment["action"]
    assert "Optional creative opportunity, not a verified weakness" in experiment["action"]
    assert experiment["category"] == "Creative opportunity"
    assert not any("biometric system is functioning" in item["observed_finding"] and item["priority"] == "High" for item in audit["findings"])
    joined = " ".join(item["title"] + item["action"] for item in audit["findings"])
    assert "the software works" not in joined.casefold()


def test_action_titles_stay_separate_from_priority_and_the_heading_matches_the_count():
    report = _audit(
        recommendations=["Show the product name at 00:00:01.000.", "Open on the attendance sheet."],
        target_audience="The crew, named in speech.",
        strengths=["The request is spoken clearly."],
    )
    observations = [observation(timestamp="00:00:01.000", on_screen_text="Book a demo")]
    audit = hybrid_analysis.build_action_audit(report, "Book a demo today.", observations)
    assert 1 <= len(audit["top_actions"]) <= 3
    assert audit["action_heading"] == hybrid_analysis.action_heading(len(audit["top_actions"]))
    assert audit["action_heading"] != "Three most important actions" or len(audit["top_actions"]) == 3
    for item in audit["top_actions"] + audit["findings"] + audit["opportunities"] + audit["business_context"] + audit["uncertainties"]:
        assert item["title"].strip() and item["action"].strip()
        rendered = hybrid_analysis.format_priority_and_title(item["priority"], item["title"])
        assert rendered.startswith(f"Priority: {item['priority']}\nTitle: ")
        assert f"{item['priority']}{item['title']}" not in rendered.replace("\n", "").replace("Priority: ", "").replace("Title: ", " ")
        assert "LowVerify" not in rendered and "&amp;" not in rendered and "&quot;" not in item["title"]
    empty = hybrid_analysis.build_action_audit(
        _audit(recommendations=[], strengths=[], target_audience="The crew, named in speech."),
        "Book a demo today.",
        [observation()],
    )
    assert empty["top_actions"] == []
    assert empty["action_heading"] == "None."
    one = hybrid_analysis.build_action_audit(
        _audit(recommendations=["Show the product name at 00:00:01.000."], target_audience="The crew, named in speech."),
        "Book a demo today.",
        [observation(timestamp="00:00:01.000")],
    )
    assert len(one["top_actions"]) == 1
    assert one["action_heading"] == "One most important action"
    assert one["top_actions"][0]["priority"] == "Medium"
    assert one["top_actions"][0]["title"] == "Show the product name at 00:00:01.000."


def test_continued_lines_are_not_called_incomplete_and_limitations_are_not_repeated():
    observations = [
        observation(timestamp="00:00:14.000-00:00:16.000", on_screen_text="Supervisors Approve The", branding="none visible"),
        observation(timestamp="00:00:16.000-00:00:18.000", on_screen_text="Payroll processes the numbers.", branding="none visible"),
        observation(timestamp="00:00:22.000-00:00:28.000", on_screen_text="Know Exactly Who Worked And", branding="none visible"),
        observation(timestamp="00:00:28.000-00:00:30.000", on_screen_text="Who Didn't?", branding="none visible"),
    ]
    report = _audit(
        limitations=[
            "The on-screen text at 00:00:14.000-00:00:16.000 is incomplete.",
            "The on-screen text at 00:00:14.000-00:00:16.000 continues in the next segment.",
            "The observations are sampled.",
            "These observations are sampled. They are not a complete frame-by-frame record.",
            "The observations are sampled.",
        ],
        recommendations=[],
        target_audience="The crew, named in speech.",
    )
    hybrid_analysis._apply_evidence_checks(report, "The supervisors approve the sheet.", observations)
    joined = " ".join(report.limitations).casefold()
    assert "incomplete" not in joined
    assert report.on_screen_text[0].startswith("00:00:14.000-00:00:16.000 | Supervisors Approve The |")
    assert "continues in next segment" in report.on_screen_text[0]
    assert report.on_screen_text[2].startswith("00:00:22.000-00:00:28.000 | Know Exactly Who Worked And |")
    assert sum(1 for item in report.limitations if "sampled" in item.casefold()) == 1
    assert len(report.limitations) == len({item.casefold() for item in report.limitations})


def test_hybrid_9_report_keeps_the_logo_and_one_capability_action():
    """The stored hybrid-9 reading put PAYMENT in the brand slot and repeated one edit."""
    observations = [
        observation(
            timestamp="00:00:16.000-00:00:18.000",
            on_screen_text="PAYMENT STATUS COMPLETED And Payroll Processes The Numbers",
            branding="none visible",
            visible="A woman typing at a computer, with a payment status pop-up.",
        ),
        observation(
            timestamp="00:00:18.000-00:00:22.000",
            on_screen_text="But No One Really Knows Who Was Actually On Site",
            branding="none visible",
            visible="A woman holding a clipboard and pen, looking confused as she flips through pages.",
        ),
        observation(
            timestamp="00:00:22.000-00:00:28.000",
            branding="FACEVIZ logo",
            on_screen_text="FACEVIZ Faceviz Verifies Real Presence Using Biometric And AI-Based Validation",
            visible="A worker looking at a smartphone screen with a face-tracking mesh.",
            product_or_interface="Smartphone",
        ),
        observation(
            timestamp="00:00:31.000-00:00:33.000",
            branding="FACEVIZ logo",
            on_screen_text="FACEVIZ BOOK A DEMO",
            visible="The FACEVIZ logo and a button.",
        ),
    ]
    transcript = "FaceVis verifies real presence using biometric and AI-based validation."
    report = _audit(
        summary="The video presents FACEVIZ as a biometric and AI-based validation system to verify real presence.",
        product_or_service="FACEVIZ, a biometric and AI-based validation system for verifying real presence.",
        main_message="The video presents FACEVIZ as a solution that verifies real presence using biometric and AI-based validation.",
        visual_analysis=(
            "An office worker inspects reports with confidence, then a worker uses facial recognition "
            "on a smartphone with a face-tracking mesh."
        ),
        weaknesses=[
            "The on-screen text at 00:00:14.000-00:00:16.000 and 00:00:22.000-00:00:28.000 is incomplete and continues in the next segment.",
            "The visual demonstration of the biometric validation process is limited to a face-tracking mesh graphic.",
        ],
        improvements=[
            "Add a clearer visual demonstration of the biometric validation process beyond the face-tracking mesh graphic.",
            "Optional experiment, not a verified defect. What to change: make the line say the video is presenting PAYMENT's advertised capability.",
        ],
        recommendations=[
            "Add a clearer visual demonstration of the biometric validation process beyond the face-tracking mesh graphic.",
            "Make the closing logo larger at 00:00:31.000-00:00:33.000.",
        ],
        target_audience="Insufficient evidence.",
    )
    hybrid_analysis._apply_evidence_checks(report, transcript, observations)
    audit = hybrid_analysis.build_action_audit(report, transcript, observations)
    generated = " ".join([
        report.summary, report.product_or_service, report.main_message, report.visual_analysis,
        *report.recommendations, *report.improvements, *report.weaknesses,
        *(item["action"] for item in audit["opportunities"] + audit["top_actions"]),
    ])
    assert "PAYMENT" not in generated
    assert "FACEVIZ" in report.product_or_service
    assert report.product_or_service.startswith("The video presents FACEVIZ as")
    assert any("PAYMENT STATUS" in line for line in report.on_screen_text)
    full = "add a short on-screen label"
    assert sum(text.casefold().count(full) for text in report.recommendations + report.improvements) == 0
    actions = [item["action"] for item in audit["opportunities"]]
    assert sum(text.casefold().count(full) for text in actions) == 1
    assert any("label naming FACEVIZ's advertised capability" in text for text in actions)
    assert hybrid_analysis._OPPORTUNITY_REFERENCE not in report.recommendations
    assert report.improvements.count(hybrid_analysis._OPPORTUNITY_REFERENCE) == 1
    assert "no timestamped observation supports" not in generated.casefold()
    assert "watch no timestamp" not in generated.casefold()
    assert report.weaknesses == ["No verified weakness established."]
    assert audit["biggest_verified_weakness"] == "No verified weakness established."
    assert not any(item["category"] == "Evidence-backed finding" and "mesh" in item["title"].casefold() for item in audit["opportunities"])
    assert audit["action_heading"] == hybrid_analysis.action_heading(len(audit["top_actions"]))
    assert len(audit["top_actions"]) == 2
    assert audit["action_heading"] == "Two most important actions"
    assert "looking confused" not in " ".join(hybrid_analysis._evidence_fields(transcript, {
        "observations": observations, "sampling_note": hybrid_analysis._SAMPLING,
    }, report)["visual_evidence"]).casefold()
    assert "with confidence" not in report.visual_analysis.casefold()
    assert "not proof that biometric verification is functioning" in report.visual_analysis.casefold()
    assert all("verified defect" not in item["category"].casefold() or "not a verified defect" in item["category"].casefold() for item in audit["opportunities"])
    assert hybrid_analysis.action_heading(0) == "None."
    assert hybrid_analysis.action_heading(1) == "One most important action"


def test_hybrid_11_report_keeps_faceviz_spelling_and_one_recommendation():
    transcript = "Manual records miss people. FaceVis verifies real presence. Book a FaceVis demo today."
    observations = [
        observation(
            timestamp="00:00:16.000-00:00:18.000",
            on_screen_text="PAYMENT STATUS COMPLETED",
            branding="none visible",
            visible="A payment status pop-up.",
        ),
        observation(
            timestamp="00:00:22.000-00:00:28.000",
            branding="FACEVIZ logo",
            on_screen_text="FACEVIZ verifies real presence using biometric validation",
            visible="A worker looking at a smartphone with a face-tracking mesh.",
            product_or_interface="Smartphone",
        ),
        observation(
            timestamp="00:00:31.000-00:00:33.000",
            branding="FACEVIZ logo",
            on_screen_text="FACEVIZ BOOK A DEMO",
            visible="The FACEVIZ logo and a button.",
        ),
    ]
    report = _audit(
        summary="The video contrasts manual attendance errors with FaceViz's biometric verification capabilities.",
        product_or_service="The video presents FACEVIZ as a biometric and AI-based attendance verification service.",
        main_message="The video presents FaceViz as a solution that verifies real presence using biometric and AI-based validation.",
        visual_analysis=(
            "At 00:00:22.000-00:00:28.000, a worker uses a smartphone with a face-tracking mesh overlay and the FACEVIZ logo. "
            "The screen shows facial recognition software."
        ),
        branding_analysis="The FACEVIZ logo is the displayed spelling at 00:00:22.000-00:00:28.000, 00:00:22.000-00:00:28.000, 00:00:31.000-00:00:33.000, 00:00:31.000-00:00:33.000.",
        speech_analysis="The speech introduces FaceViz as a verification tool.",
        strengths=["Clear problem-solution structure contrasting manual errors with automated verification."],
        weaknesses=["No verified weakness established."],
        improvements=["See creative opportunity: Label the advertised capability at the product frame."],
        recommendations=[
            "Consider adding a brief visual demonstration of the software interface beyond the phone overlay.",
            "See creative opportunity: Label the advertised capability at the product frame.",
        ],
        message_consistency=(
            "Possible ASR brand-name transcription variation — human verification required. "
            "Displayed brand spelling at 00:00:22.000-00:00:28.000, 00:00:31.000-00:00:33.000: \"FACEVIZ\". "
            "Whisper transcribed \"FaceVis\". This is not evidence of incorrect pronunciation. "
            "Insufficient evidence."
        ),
        target_audience="Insufficient evidence.",
    )
    hybrid_analysis._apply_evidence_checks(report, transcript, observations)
    audit = hybrid_analysis.build_action_audit(report, transcript, observations)
    assert transcript == "Manual records miss people. FaceVis verifies real presence. Book a FaceVis demo today."
    assert "FaceViz" not in report.summary and "FACEVIZ" in report.summary
    assert "biometric verification capabilities" not in report.summary
    assert report.main_message.startswith("The video presents FACEVIZ as")
    assert "FaceVis" in report.message_consistency and "FACEVIZ" in report.message_consistency
    assert not report.message_consistency.endswith("Insufficient evidence.")
    assert "PAYMENT" not in report.branding_analysis
    assert report.branding_analysis.count("00:00:22.000-00:00:28.000") == 1
    assert report.branding_analysis.count("00:00:31.000-00:00:33.000") == 1
    assert "facial recognition" not in report.visual_analysis.casefold()
    assert "not proof" in report.visual_analysis.casefold()
    assert "automated verification" not in " ".join(report.strengths).casefold()
    assert report.weaknesses == ["No verified weakness established."]
    assert audit["biggest_verified_weakness"] == "No verified weakness established."
    assert report.improvements == [hybrid_analysis._OPPORTUNITY_REFERENCE]
    assert hybrid_analysis._OPPORTUNITY_REFERENCE not in report.recommendations
    assert "phone overlay" not in " ".join(report.recommendations).casefold()
    long = "add a short on-screen label"
    assert sum(item["action"].casefold().count(long) for item in audit["opportunities"]) == 1
    [opportunity] = audit["opportunities"]
    assert opportunity["category"] == "Creative opportunity"
    assert "not a verified weakness" in opportunity["action"].casefold()
    assert "What to change:" in opportunity["action"] and "Where:" in opportunity["action"]
    assert "Why it could help:" in opportunity["action"] and "How to test:" in opportunity["action"]
    assert "does not guarantee" in opportunity["action"]
    assert all(long not in (item.get("action") or "").casefold() for item in audit["findings"])
    assert "PAYMENT" not in hybrid_analysis._branding_from_evidence(observations)
    stored_summary = "The video contrasts manual attendance errors with FaceViz's biometric verification capabilities."
    shown_summary = hybrid_analysis.present_report_text("summary", stored_summary)
    assert "FaceViz" not in shown_summary and "FACEVIZ" in shown_summary
    assert "biometric verification capabilities" not in shown_summary
    stored_speech = "The speech introduces FaceViz as a verification tool."
    shown_speech = hybrid_analysis.present_report_text("speech_analysis", stored_speech)
    assert "FACEVIZ" in shown_speech and "advertised verification" in shown_speech
    assert "verification tool" not in shown_speech
    assert hybrid_analysis.present_report_text("transcript", transcript) == transcript
    assert hybrid_analysis.present_report_text("on_screen_text", "PAYMENT STATUS COMPLETED") == "PAYMENT STATUS COMPLETED"
    shown_message = hybrid_analysis.present_report_text("message_consistency", report.message_consistency + " Insufficient evidence.")
    assert "Possible ASR brand-name transcription variation" not in shown_message
    assert shown_message == "Insufficient evidence."
    shown_brand = hybrid_analysis.present_report_text(
        "branding_analysis",
        "The FACEVIZ logo is the displayed spelling at 00:00:22.000-00:00:28.000, 00:00:22.000-00:00:28.000, 00:00:31.000-00:00:33.000, 00:00:31.000-00:00:33.000.",
    )
    assert shown_brand.count("00:00:22.000-00:00:28.000") == 1 and shown_brand.count("00:00:31.000-00:00:33.000") == 1
    assert "PAYMENT" not in shown_brand
    stored_visual = "The screen shows facial recognition software on a smartphone with a face-tracking mesh."
    shown_visual = hybrid_analysis.present_report_text("visual_analysis", stored_visual)
    assert "facial recognition" not in shown_visual.casefold()
    assert shown_visual.casefold().count("not proof") == 1
    collapsed = hybrid_analysis.collapse_references([
        "Consider adding a brief visual demonstration of the software interface beyond the phone overlay.",
        hybrid_analysis._OPPORTUNITY_REFERENCE,
    ], keep_reference=False)
    assert collapsed == []
    assert hybrid_analysis.collapse_references([
        hybrid_analysis._OPPORTUNITY_REFERENCE,
        "Consider adding a brief visual demonstration of the software interface beyond the phone overlay.",
    ]) == [hybrid_analysis._OPPORTUNITY_REFERENCE]
    from app.services.ad_report import format_labeled_line
    labeled = format_labeled_line("Strongest element", "Clear problem-solution structure")
    assert labeled == "**Strongest element**\n\nClear problem-solution structure"
    assert "elementClear" not in labeled
    weakness = format_labeled_line("Biggest verified weakness", "No verified weakness established.")
    assert "weaknessNo" not in weakness


def test_a_shorter_provider_object_fills_the_report_and_a_cut_off_object_does_not():
    observations = [
        observation(timestamp="00:00:16.000-00:00:18.000", on_screen_text="PAYMENT STATUS", branding="none visible"),
        observation(timestamp="00:00:22.000-00:00:28.000", branding="FACEVIZ logo", on_screen_text="FACEVIZ BOOK A DEMO"),
    ]
    compact = {
        "summary": "The opening shows an attendance sheet.",
        "speech_analysis": "Speech asks for a demo.",
        "strengths": ["The request is spoken."],
        "weaknesses": [],
        "recommendations": ["Make the next step clear after the invitation."],
    }
    report = video_analysis.parse_report(hybrid_analysis.expand_provider_report(
        json.dumps(compact), "Book a demo today.", observations,
    ))
    assert set(report.model_dump()) == set(video_analysis.VideoReport.model_fields)
    assert report.summary == "The opening shows an attendance sheet."
    assert "FACEVIZ" in report.branding_analysis and "PAYMENT" not in report.branding_analysis
    assert "book a demo" in report.cta_text.casefold()
    assert report.target_audience == "Insufficient evidence."
    assert report.hook_effectiveness.startswith("Not assessed")
    assert "timestamped" in report.visual_analysis
    hybrid_analysis._apply_evidence_checks(report, "Book a demo today.", observations)
    assert any("PAYMENT STATUS" in line for line in report.on_screen_text)
    assert report.weaknesses == ["No verified weakness established."]
    with pytest.raises(video_analysis.ReportError):
        hybrid_analysis.expand_provider_report('{"summary": "cut', "Book a demo today.", observations)
    missing = {key: value for key, value in compact.items() if key != "recommendations"}
    with pytest.raises(video_analysis.ReportError):
        hybrid_analysis.expand_provider_report(json.dumps(missing), "Book a demo today.", observations)
    with pytest.raises(video_analysis.ReportError):
        hybrid_analysis.expand_provider_report(
            "Report: " + json.dumps(compact) + " complete.",
            "Book a demo today.",
            observations,
        )
    empty = dict(compact, summary="  ")
    with pytest.raises(video_analysis.ReportError):
        video_analysis.parse_report(hybrid_analysis.expand_provider_report(
            json.dumps(empty), "Book a demo today.", observations,
        ))
    limited = SimpleNamespace(choices=[SimpleNamespace(finish_reason="length")])
    assert hybrid_analysis._hit_output_limit(limited, 100) is True
    assert hybrid_analysis._hit_output_limit(SimpleNamespace(choices=[]), 980) is True


@pytest.mark.parametrize("changes", [
    {"summary": ["not a string"]},
    {"strengths": "not an array"},
    {"recommendations": ["supported", 4]},
    {"unexpected": "extra key"},
    {"speech_analysis": "A line at 00:00:01.000 is spoken."},
    {"summary": "s" * (hybrid_analysis.MAX_PROVIDER_TEXT_CHARS + 1)},
    {"strengths": ["item"] * (hybrid_analysis.MAX_PROVIDER_LIST_ITEMS + 1)},
    {"recommendations": ["r" * (hybrid_analysis.MAX_PROVIDER_LIST_ITEM_CHARS + 1)]},
])
def test_provider_object_must_match_the_compact_schema(changes):
    observations = [observation()]
    payload = {
        "summary": "A concise summary.",
        "speech_analysis": "Insufficient evidence.",
        "strengths": [],
        "weaknesses": [],
        "recommendations": [],
    }
    payload.update(changes)
    with pytest.raises(video_analysis.ReportError):
        hybrid_analysis.expand_provider_report(
            json.dumps(payload),
            "Book a demo today.",
            observations,
        )


def test_provider_response_size_is_bounded():
    oversized = '{"summary":"' + ("a" * hybrid_analysis.MAX_PROVIDER_RESPONSE_CHARS) + '"}'
    with pytest.raises(video_analysis.ReportError):
        hybrid_analysis.expand_provider_report(
            oversized,
            "Book a demo today.",
            [observation()],
        )


def test_provider_object_rejects_non_json_constants():
    with pytest.raises(video_analysis.ReportError):
        hybrid_analysis.expand_provider_report(
            '{"summary": NaN}',
            "Book a demo today.",
            [observation()],
        )
