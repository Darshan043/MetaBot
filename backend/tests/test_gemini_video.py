"""Gemini video evidence. The provider is mocked, so these tests make no network calls."""

import json
import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from threading import Barrier
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from google.genai import _interactions_errors as interaction_errors
from google.genai import errors, types
from pydantic import ValidationError

from app.main import app
from app.models import AnalysisStage, ApiUsage, Asset, CreativeAnalysis, utcnow
from app.services import analysis, config_store, gemini_api, gemini_video, storage, twelvelabs_video

KEY = "AIzaSy-test-gemini-key-not-real"


def observation(**overrides):
    data = {
        "timestamp": "00:01",
        "scene": "A person holds a phone.",
        "visible": "One person and a phone.",
        "on_screen_text": "none visible",
        "branding": "none visible",
        "product_or_interface": "A phone screen is visible.",
        "transition": "not established",
        "uncertainty": "Small text is unclear.",
    }
    data.update(overrides)
    return data


def evidence_json(**overrides):
    body = {"observations": [observation()], "limitations": "Sampled visual reading.", "target_audience": "everyone"}
    body.update(overrides)
    return json.dumps(body)


class FakeGemini:
    """Stands in for the Files API and generateContent. It never opens a socket."""

    def __init__(self):
        self.uploads = 0
        self.gets = 0
        self.analyses = 0
        self.finds = 0
        self.state = "PROCESSING"
        self.fail_upload = None
        self.fail_get = None
        self.fail_analyse = None
        self.fail_find = None
        self.remote = None
        self.text = evidence_json()
        self.input_tokens = 1000
        self.output_tokens = 500
        self.block_upload = False
        self.last_analyse = None
        self.last_stage_label = None
        self.interaction_status = "in_progress"
        self.fetches = 0
        self.fail_fetch = None
        self.last_fetch = None

    def find(self, display_name):
        self.finds += 1
        if self.fail_find:
            raise self.fail_find
        if self.remote is not None and self.remote.display_name == display_name:
            return self.remote
        return None

    def upload(self, path, display_name, mime_type):
        self.uploads += 1
        if self.block_upload:
            raise AssertionError("video uploaded again")
        if self.fail_upload:
            raise self.fail_upload
        self.remote = gemini_video.RemoteFile(
            name="files/abc123",
            uri="https://generativelanguage.googleapis.com/v1beta/files/abc123",
            state=self.state,
            display_name=display_name,
            mime_type=mime_type,
        )
        return self.remote

    def get(self, name):
        self.gets += 1
        if self.fail_get:
            raise self.fail_get
        remote = self.remote
        return gemini_video.RemoteFile(
            name=remote.name, uri=remote.uri, state=self.state, display_name=remote.display_name,
            mime_type=remote.mime_type, expiration_time=remote.expiration_time,
        )

    def analyse(self, *, model, uri, mime_type, stage_label):
        self.analyses += 1
        self.last_analyse = {"model": model, "uri": uri, "mime_type": mime_type}
        self.last_stage_label = stage_label
        if self.fail_analyse:
            raise self.fail_analyse
        return gemini_video.ModelReply(
            "", None, None, interaction_id="interactions/reading-1", status="in_progress",
        )

    def fetch(self, interaction_id):
        self.fetches += 1
        self.last_fetch = interaction_id
        if self.fail_fetch:
            raise self.fail_fetch
        finished = self.interaction_status == "completed"
        return gemini_video.ModelReply(
            self.text if finished else "",
            self.input_tokens if finished else None,
            self.output_tokens if finished else None,
            interaction_id=interaction_id,
            status=self.interaction_status,
        )


def video_asset(db, payload=b"video-bytes-for-gemini"):
    token = uuid.uuid4().hex[:12]
    path = storage.stem_for("folders", token).with_suffix(".mp4")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    asset = Asset(
        platform="meta", external_id=f"gemini-{token}", kind="video", source="folder",
        ref_code="FZ-0001", analysis_status="done", analysis_error="", preview_only=False,
        file_path=storage.relative(path),
    )
    db.add(asset)
    db.commit()
    db.add(CreativeAnalysis(asset_id=asset.id, model="qwen/qwen3.8-27b", data={
        "summary": "Kept.", "hook_description": "Old hook.", "transcript": "Saved test transcript.",
        "duration_seconds": 2.0, "transcript_sha256": twelvelabs_video.file_digest(path),
    }))
    db.commit()
    return asset


def stage_row(db, asset_id):
    db.expire_all()
    return db.query(AnalysisStage).filter_by(asset_id=asset_id, stage="gemini").one()


def quota_error():
    return errors.ClientError(429, {"error": {
        "code": 429, "status": "RESOURCE_EXHAUSTED",
        "message": f"Quota exceeded for {KEY}",
    }})


def rate_limit_error(retry_after=None):
    headers = {"retry-after": str(retry_after)} if retry_after is not None else {}
    response = httpx.Response(429, headers=headers, request=httpx.Request("GET", "https://example.invalid"))
    return errors.ClientError(429, {"error": {
        "code": 429, "status": "RESOURCE_EXHAUSTED",
        "message": "Too many requests. Try again later.",
    }}, response=response)


def test_retry_after_header_is_honoured_with_a_capped_exponential_backoff(db):
    from datetime import datetime

    asset = video_asset(db)
    gemini_video.queue(db, asset)
    gateway = FakeGemini()
    gateway.fail_find = rate_limit_error(120)
    moment = datetime(2026, 12, 13, 10, 0, 0)
    clock = lambda: moment

    gemini_video.advance(gateway=gateway, now=clock)
    saved = stage_row(db, asset.id)
    assert saved.status == "pending"
    assert saved.result["retry_attempts"] == 1
    assert saved.result["retry_at"] == "2026-12-13T10:02:00"
    assert gateway.finds == 1
    assert gemini_video.advance(gateway=gateway, now=clock) is None
    assert gateway.finds == 1

    moment += timedelta(seconds=120)
    gemini_video.advance(gateway=gateway, now=clock)
    saved = stage_row(db, asset.id)
    assert saved.status == "pending" and saved.result["retry_attempts"] == 2
    assert saved.result["retry_at"] == "2026-12-13T10:04:00"

    moment += timedelta(seconds=120)
    gemini_video.advance(gateway=gateway, now=clock)
    saved = stage_row(db, asset.id)
    assert saved.status == "failed"
    assert "stopped after 3 attempts" in saved.safe_error
    assert gateway.finds == 3


def test_retry_after_milliseconds_are_supported():
    from datetime import datetime

    response = httpx.Response(
        503, headers={"retry-after-ms": "2500"}, request=httpx.Request("GET", "https://example.invalid"),
    )
    exc = errors.ServerError(503, {"error": {"message": "busy"}}, response=response)
    assert gemini_video._retry_after_seconds(exc, datetime(2026, 12, 13)) == 3


def auth_error():
    return errors.ClientError(401, {"error": {
        "code": 401, "status": "UNAUTHENTICATED",
        "message": f"API key not valid. {KEY}",
    }})


def test_prompt_asks_for_timestamps_and_refuses_inferences():
    text = gemini_video.PROMPT.casefold()
    assert "timestamp" in text
    assert "on-screen text" in text or "on_screen_text" in text
    assert "campaign performance" in text
    assert "demographic" in text
    assert "frame by frame" in text
    assert "speech is not part of this reading" in text
    required = gemini_video.RESPONSE_SCHEMA["properties"]["observations"]["items"]["required"]
    assert "timestamp" in required and "uncertainty" in required and "visible" in required


def test_evidence_keeps_timestamps_and_drops_inferences():
    parsed = gemini_video.parse_evidence(evidence_json(), 2.0)
    assert parsed["observations"][0]["timestamp"] == "00:01"
    assert parsed["observations"][0]["visible"] == "One person and a phone."
    assert "target_audience" not in parsed
    assert "complete frame-by-frame" in parsed["sampling_note"]
    with pytest.raises(gemini_video.GeminiError, match="timestamp"):
        gemini_video.parse_evidence(evidence_json(observations=[observation(timestamp="later")]), 2.0)
    with pytest.raises(gemini_video.GeminiError, match="could not be read"):
        gemini_video.parse_evidence("not json", 2.0)
    missing = observation()
    missing.pop("timestamp")
    with pytest.raises(gemini_video.GeminiError, match="missing or invalid timestamp"):
        gemini_video.parse_evidence(evidence_json(observations=[missing]), 2.0)


@pytest.mark.parametrize("timestamp", [
    "", "unclear", "00:1", "00:60", "1:02:03", "00:01 trailing", "-00:01", "00:01-",
])
def test_timestamp_validation_rejects_missing_uncertain_or_malformed_values(timestamp):
    with pytest.raises(gemini_video.GeminiError):
        gemini_video.parse_evidence(evidence_json(observations=[observation(timestamp=timestamp)]), 10)


@pytest.mark.parametrize("timestamp", ["00:03-00:02", "00:11", "00:01-00:11", "00:99:00"])
def test_timestamp_validation_rejects_reversed_or_out_of_range_values(timestamp):
    with pytest.raises(gemini_video.GeminiError):
        gemini_video.parse_evidence(evidence_json(observations=[observation(timestamp=timestamp)]), 10)


def test_timestamp_validation_accepts_complete_points_and_ordered_ranges():
    parsed = gemini_video.parse_evidence(evidence_json(observations=[
        observation(timestamp="00:01.250"), observation(timestamp="00:01-00:02"),
        observation(timestamp="00:00:01-00:00:02"),
    ]), 2)
    assert [item["timestamp"] for item in parsed["observations"]] == [
        "00:01.250", "00:01-00:02", "00:00:01-00:00:02",
    ]


def test_default_model_and_client_do_not_retry(db, monkeypatch):
    assert config_store.get(db, "gemini_model") == "gemini-3.6-flash"
    assert gemini_api.estimate_cost("gemini-3.6-flash", 1000, 500, on=date(2026, 12, 12)) == 0.002625
    assert gemini_api.estimate_cost("gemini-3.6-flash", 1_000_000, 1_000_000, on=date(2027, 1, 1)) == 9.0
    assert gemini_api.estimate_cost("gemini-3.1-flash-lite", 1000, 500, on=date(2026, 12, 12)) is None
    config_store.put(db, "gemini_api_key", KEY)
    db.commit()
    captured = {}

    def fake_client(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(gemini_api.genai, "Client", fake_client)
    gemini_api.client(db)
    assert captured["api_key"] == KEY
    assert captured["http_options"].timeout == gemini_api.REQUEST_TIMEOUT_MS
    assert captured["http_options"].retry_options.attempts == 1
    public = json.dumps(config_store.public_settings(db))
    assert KEY not in public
    assert "gemini_api_key" not in config_store.public_settings(db)


def test_token_counts_include_thinking_tokens():
    usage = SimpleNamespace(total_input_tokens=10, total_output_tokens=4, total_thought_tokens=1)
    assert gemini_video._token_counts(usage) == (10, 5)
    assert gemini_video._token_counts(None) == (None, None)
    assert gemini_video._token_counts(SimpleNamespace()) == (None, None)
    assert gemini_video._token_counts(SimpleNamespace(total_input_tokens=3, total_thought_tokens=2)) == (3, 2)


def test_sdk_gateway_uploads_once_and_asks_for_structured_json(tmp_path):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"not-a-real-video")
    captured = {}

    class Files:
        def list(self, *, config):
            captured["list"] = config
            return [types.File(name="files/other", display_name="mb-other", state="ACTIVE")]

        def upload(self, *, file, config):
            captured["upload"] = {"file": file, "config": config}
            return types.File(
                name="files/abc", uri="https://generativelanguage.googleapis.com/v1beta/files/abc",
                state="PROCESSING", display_name=config["display_name"], mime_type=config["mime_type"],
            )

        def get(self, *, name):
            captured["get"] = name
            return types.File(
                name=name, uri="https://generativelanguage.googleapis.com/v1beta/files/abc",
                state="ACTIVE", mime_type="video/mp4",
            )

    class Interactions:
        def create(self, **kwargs):
            captured["create"] = kwargs
            return SimpleNamespace(id="interactions/abc", status="in_progress", output_text="", usage=None)

        def get(self, interaction_id):
            captured["fetch"] = interaction_id
            return SimpleNamespace(
                id=interaction_id, status="completed", output_text=evidence_json(),
                usage=SimpleNamespace(total_input_tokens=10, total_output_tokens=4, total_thought_tokens=1),
            )

    gateway = gemini_video.SdkGateway.__new__(gemini_video.SdkGateway)
    gateway._client = SimpleNamespace(files=Files(), interactions=Interactions())
    gateway.model = "gemini-3.6-flash"

    assert gateway.find("mb-missing") is None
    uploaded = gateway.upload(path, "mb-digest", "video/mp4")
    assert uploaded.name == "files/abc"
    assert captured["upload"]["config"] == {"display_name": "mb-digest", "mime_type": "video/mp4"}
    assert gateway.get("files/abc").state == "ACTIVE"
    started = gateway.analyse(model="gemini-3.6-flash", uri=uploaded.uri, mime_type="video/mp4", stage_label="stage-1")
    assert started.interaction_id == "interactions/abc" and started.status == "in_progress"
    sent = captured["create"]
    assert sent["model"] == "gemini-3.6-flash"
    assert sent["background"] is True
    assert sent["labels"] == {"metabot_stage": "stage-1"}
    assert "automatic_continuation" not in sent
    assert sent["generation_config"] == {"temperature": 0}
    assert sent["response_format"]["mime_type"] == "application/json"
    assert sent["response_format"]["schema"] == gemini_video.RESPONSE_SCHEMA
    assert sent["input"][0] == {"type": "video", "uri": uploaded.uri, "mime_type": "video/mp4"}
    assert sent["input"][1] == {"type": "text", "text": gemini_video.PROMPT}
    reply = gateway.fetch(started.interaction_id)
    assert reply.input_tokens == 10 and reply.output_tokens == 5
    assert captured["fetch"] == "interactions/abc"


def test_background_request_omits_automatic_continuation_and_is_accepted():
    from google.genai._gaos.google_genai import _normalize_create_body
    from google.genai._interactions_continuation import ContinuationRequest

    captured = {}

    class Interactions:
        def create(self, **kwargs):
            captured["create"] = kwargs
            return SimpleNamespace(id="interactions/abc", status="in_progress", output_text="", usage=None)

    gateway = gemini_video.SdkGateway.__new__(gemini_video.SdkGateway)
    gateway._client = SimpleNamespace(interactions=Interactions())
    gateway.analyse(model="gemini-3.6-flash", uri="https://example.invalid/files/placeholder", mime_type="video/mp4", stage_label="stage-2")
    sent = captured["create"]
    assert sent["background"] is True
    assert "automatic_continuation" not in sent
    prepared = ContinuationRequest.from_create_args(
        request=None,
        body=sent,
        automatic_continuation=None,
        normalize_body=_normalize_create_body,
    )
    assert prepared.body["background"] is True
    assert prepared.enable_continuation is False


def test_analysis_is_stored_without_replacing_the_groq_report(db, monkeypatch):
    monkeypatch.setattr(gemini_api, "pricing_day", lambda: date(2026, 12, 12))
    asset = video_asset(db)
    db.add(ApiUsage(
        request_id="groq-kept", provider="groq", model="qwen/qwen3.8-27b", status="succeeded", estimated_cost=0.0028,
    ))
    db.commit()
    gateway = FakeGemini()
    gemini_video.queue(db, asset)
    gemini_video.advance(gateway=gateway)
    assert gateway.uploads == 1 and gateway.analyses == 0
    saved = stage_row(db, asset.id)
    assert saved.remote_id == "files/abc123"
    assert saved.model == "gemini-3.6-flash"
    assert saved.status == "pending" and saved.result["phase"] == "poll"

    gemini_video.advance(gateway=gateway)
    assert gateway.uploads == 1 and gateway.gets == 1 and gateway.analyses == 0
    assert stage_row(db, asset.id).result["last_state"] == "PROCESSING"

    gateway.state = "ACTIVE"
    gemini_video.advance(gateway=gateway)
    saved = stage_row(db, asset.id)
    assert gateway.uploads == 1 and gateway.analyses == 1 and gateway.fetches == 0
    assert saved.status == "pending" and saved.result["interaction_id"] == "interactions/reading-1"
    assert saved.result["phase"] == "interact"

    gemini_video.advance(gateway=gateway)
    assert gateway.analyses == 1 and gateway.fetches == 1
    assert stage_row(db, asset.id).status == "pending"
    assert stage_row(db, asset.id).result["interaction_status"] == "in_progress"

    gateway.interaction_status = "completed"
    gemini_video.advance(gateway=gateway)
    saved = stage_row(db, asset.id)
    assert gateway.uploads == 1 and gateway.analyses == 1 and gateway.fetches == 2
    assert saved.status == "ready"
    assert saved.result["observations"][0]["timestamp"] == "00:01"
    assert "target_audience" not in saved.result
    assert "frame-by-frame" in saved.result["sampling_note"]
    assert saved.safe_error == ""
    assert gateway.last_analyse["model"] == "gemini-3.6-flash"
    usage = db.query(ApiUsage).filter_by(provider="gemini").one()
    assert usage.status == "succeeded"
    assert usage.model == "gemini-3.6-flash"
    assert usage.input_tokens == 1000 and usage.output_tokens == 500
    assert usage.estimated_cost == 0.002625
    assert db.get(ApiUsage, usage.id).request_id.startswith(f"gemini-{asset.id}-")
    kept = db.query(ApiUsage).filter_by(request_id="groq-kept").one()
    assert kept.status == "succeeded" and kept.estimated_cost == 0.0028
    report = db.get(CreativeAnalysis, asset.id)
    assert report.model == "qwen/qwen3.8-27b"
    assert report.data["summary"] == "Kept." and report.data["hook_description"] == "Old hook."
    asset = db.get(Asset, asset.id)
    assert asset.analysis_status == "done" and asset.analysis_error == ""

    gemini_video.advance(gateway=gateway)
    assert gateway.uploads == 1 and gateway.analyses == 1


def test_a_valid_remote_file_is_not_uploaded_again(db):
    asset = video_asset(db)
    stage = gemini_video.queue(db, asset)
    gateway = FakeGemini()
    gateway.remote = gemini_video.RemoteFile(
        name="files/existing", uri="https://generativelanguage.googleapis.com/v1beta/files/existing",
        state="PROCESSING", display_name=gemini_video.display_name_for(stage.file_sha256), mime_type="video/mp4",
    )
    gemini_video.advance(gateway=gateway)
    assert gateway.uploads == 0
    assert stage_row(db, asset.id).remote_id == "files/existing"
    gemini_video.queue(db, asset)
    assert db.query(AnalysisStage).filter_by(asset_id=asset.id).count() == 1


def test_restart_reuses_the_saved_remote_file(db):
    asset = video_asset(db)
    gemini_video.queue(db, asset)
    gateway = FakeGemini()
    gemini_video.advance(gateway=gateway)
    saved = stage_row(db, asset.id)
    saved.status = "running"
    db.commit()
    gateway.block_upload = True
    assert gemini_video.advance(gateway=gateway) is None
    assert gateway.uploads == 1 and gateway.gets == 0
    gemini_video.release_interrupted(db)
    gemini_video.advance(gateway=gateway)
    assert gateway.uploads == 1 and gateway.gets == 1 and gateway.analyses == 0
    assert stage_row(db, asset.id).remote_id == "files/abc123"
    assert stage_row(db, asset.id).status == "pending"


def test_only_one_worker_can_claim_a_stage(db):
    asset = video_asset(db)
    stage = gemini_video.queue(db, asset)
    barrier = Barrier(2)

    def try_claim():
        barrier.wait()
        return gemini_video.claim(stage.id)

    with ThreadPoolExecutor(max_workers=2) as executor:
        claims = list(executor.map(lambda _index: try_claim(), range(2)))
    assert sorted(claims) == [False, True]
    gateway = FakeGemini()
    gateway.block_upload = True
    assert gemini_video.advance(gateway=gateway) is None
    assert gateway.uploads == 0


def test_legacy_pending_gemini_stage_waits_until_whisper_is_saved(db):
    asset = video_asset(db)
    stage = gemini_video.queue(db, asset)
    asset.analysis_status = "waiting"
    record = db.get(CreativeAnalysis, asset.id)
    record.data = {"summary": "Kept."}
    db.commit()
    gateway = FakeGemini()

    assert gemini_video.advance(gateway=gateway) is None
    assert stage_row(db, asset.id).status == "pending"
    assert gateway.finds == 0 and gateway.uploads == 0 and gateway.analyses == 0
    assert analysis.reconcile_waiting() == []
    db.expire_all()
    assert db.get(Asset, asset.id).analysis_status == "pending"


def test_gemini_stage_rejects_a_video_that_changed_after_queueing(db):
    asset = video_asset(db)
    stage = gemini_video.queue(db, asset)
    path = storage.resolve(asset.file_path)
    path.write_bytes(path.read_bytes() + b"changed")
    gateway = FakeGemini()

    gemini_video.advance(gateway=gateway)
    saved = stage_row(db, asset.id)
    assert saved.status == "failed"
    assert "video changed" in saved.safe_error.casefold()
    assert gateway.finds == 0 and gateway.uploads == 0 and gateway.analyses == 0
    assert saved.file_sha256 != gemini_video.file_digest(path)


def test_an_expired_file_is_not_uploaded_on_the_tick_that_discovers_it(db):
    asset = video_asset(db)
    gemini_video.queue(db, asset)
    gateway = FakeGemini()
    gemini_video.advance(gateway=gateway)
    saved = stage_row(db, asset.id)
    result = dict(saved.result)
    result["uploaded_at"] = (utcnow() - timedelta(hours=49)).isoformat(timespec="seconds")
    saved.result = result
    db.commit()
    gateway.block_upload = True
    gemini_video.advance(gateway=gateway)
    saved = stage_row(db, asset.id)
    assert gateway.uploads == 1
    assert saved.remote_id == "" and saved.status == "pending"
    assert saved.safe_error == "The Gemini file expired."
    gateway.block_upload = False
    gateway.remote = gemini_video.RemoteFile(
        name="files/stale", uri="https://generativelanguage.googleapis.com/v1beta/files/stale",
        state="ACTIVE", display_name=gemini_video.display_name_for(saved.file_sha256), mime_type="video/mp4",
        expiration_time=utcnow() - timedelta(minutes=1),
    )
    gemini_video.advance(gateway=gateway)
    assert gateway.uploads == 2
    assert stage_row(db, asset.id).remote_id == "files/abc123"


def test_a_missing_remote_file_is_uploaded_again_on_the_following_tick(db):
    asset = video_asset(db)
    gemini_video.queue(db, asset)
    gateway = FakeGemini()
    gemini_video.advance(gateway=gateway)
    gateway.fail_get = errors.ClientError(404, {"error": {"code": 404, "status": "NOT_FOUND", "message": "gone"}})
    gateway.block_upload = True
    gemini_video.advance(gateway=gateway)
    assert gateway.uploads == 1 and gateway.gets == 1
    assert stage_row(db, asset.id).remote_id == ""
    gateway.fail_get = None
    gateway.block_upload = False
    gateway.remote = None
    gemini_video.advance(gateway=gateway)
    assert gateway.uploads == 2
    assert stage_row(db, asset.id).remote_id == "files/abc123"


def test_a_remote_expiration_time_clears_the_file_without_uploading(db):
    asset = video_asset(db)
    gemini_video.queue(db, asset)
    gateway = FakeGemini()
    gemini_video.advance(gateway=gateway)
    gateway.remote = gemini_video.RemoteFile(
        name="files/abc123", uri="https://generativelanguage.googleapis.com/v1beta/files/abc123",
        state="ACTIVE", display_name=gateway.remote.display_name, mime_type="video/mp4",
        expiration_time=utcnow() - timedelta(seconds=1),
    )
    gateway.block_upload = True
    gemini_video.advance(gateway=gateway)
    assert gateway.uploads == 1 and gateway.analyses == 0
    assert stage_row(db, asset.id).remote_id == ""


def test_quota_and_auth_failures_keep_the_previous_report(db, caplog):
    asset = video_asset(db)
    gemini_video.queue(db, asset)
    gateway = FakeGemini()
    gateway.fail_upload = auth_error()
    gemini_video.advance(gateway=gateway)
    saved = stage_row(db, asset.id)
    assert saved.status == "failed"
    assert saved.safe_error == "The Gemini API key was rejected."
    assert KEY not in saved.safe_error and KEY not in caplog.text
    assert gateway.uploads == 1
    usage = db.query(ApiUsage).filter_by(provider="gemini").one()
    assert usage.status == "failed" and usage.input_tokens is None and usage.estimated_cost is None
    gemini_video.advance(gateway=gateway)
    assert gateway.uploads == 1
    report = db.get(CreativeAnalysis, asset.id)
    assert report.data["summary"] == "Kept."

    saved.status = "pending"
    saved.remote_id = ""
    saved.safe_error = ""
    saved.result = {"phase": "upload"}
    db.commit()
    db.query(ApiUsage).filter_by(provider="gemini").delete()
    db.commit()
    gateway.fail_upload = None
    gateway.state = "ACTIVE"
    gateway.fail_analyse = quota_error()
    gemini_video.advance(gateway=gateway)
    gemini_video.advance(gateway=gateway)
    saved = stage_row(db, asset.id)
    assert saved.status == "failed"
    assert saved.safe_error == "Gemini quota is exhausted."
    assert KEY not in saved.safe_error and KEY not in caplog.text
    assert gateway.uploads == 2 and gateway.analyses == 1
    gemini_video.advance(gateway=gateway)
    assert gateway.analyses == 1
    assert db.get(CreativeAnalysis, asset.id).data["summary"] == "Kept."
    assert db.get(Asset, asset.id).analysis_status == "done"


def test_rate_limit_is_distinct_from_quota(db):
    asset = video_asset(db)
    gemini_video.queue(db, asset)
    gateway = FakeGemini()
    gateway.state = "ACTIVE"
    gateway.fail_analyse = rate_limit_error()
    gemini_video.advance(gateway=gateway)
    gemini_video.advance(gateway=gateway)
    saved = stage_row(db, asset.id)
    assert saved.safe_error == "Gemini rate limit reached. The request can be tried again later."
    assert "quota" not in saved.safe_error.casefold()
    assert db.get(CreativeAnalysis, asset.id).data["hook_description"] == "Old hook."


def test_timeout_retries_analysis_without_another_upload(db):
    asset = video_asset(db)
    gemini_video.queue(db, asset)
    gateway = FakeGemini()
    gateway.state = "ACTIVE"
    gemini_video.advance(gateway=gateway)
    gemini_video.advance(gateway=gateway)
    gateway.fail_fetch = httpx.TimeoutException("slow")
    gemini_video.advance(gateway=gateway)
    saved = stage_row(db, asset.id)
    assert saved.status == "pending" and saved.result["phase"] == "interact"
    assert saved.result["interaction_id"] == "interactions/reading-1"
    assert saved.safe_error.startswith("Gemini did not respond in time. Attempt 1 of 3;")
    assert gateway.uploads == 1 and gateway.analyses == 1 and gateway.fetches == 1
    gateway.fail_fetch = None
    gateway.interaction_status = "completed"
    due = datetime.fromisoformat(saved.result["retry_at"]) + timedelta(seconds=1)
    gemini_video.advance(gateway=gateway, now=lambda: due)
    assert gateway.uploads == 1 and gateway.analyses == 1 and gateway.fetches == 2
    assert stage_row(db, asset.id).status == "ready"
    assert db.get(CreativeAnalysis, asset.id).data["summary"] == "Kept."


def test_network_error_while_polling_keeps_the_remote_file(db):
    asset = video_asset(db)
    gemini_video.queue(db, asset)
    gateway = FakeGemini()
    gemini_video.advance(gateway=gateway)
    gateway.fail_get = httpx.ConnectError("down")
    gateway.block_upload = True
    gemini_video.advance(gateway=gateway)
    saved = stage_row(db, asset.id)
    assert saved.status == "pending" and saved.remote_id == "files/abc123"
    assert saved.safe_error.startswith("Gemini could not be reached. Attempt 1 of 3;")
    assert gateway.uploads == 1 and gateway.analyses == 0
    gateway.fail_get = None
    gateway.block_upload = False
    gateway.state = "ACTIVE"
    due = datetime.fromisoformat(saved.result["retry_at"]) + timedelta(seconds=1)
    gemini_video.advance(gateway=gateway, now=lambda: due)
    gateway.interaction_status = "completed"
    gemini_video.advance(gateway=gateway)
    assert gateway.uploads == 1 and gateway.analyses == 1
    assert stage_row(db, asset.id).status == "ready"


def test_a_failed_file_does_not_replace_the_report(db):
    asset = video_asset(db)
    gemini_video.queue(db, asset)
    gateway = FakeGemini()
    gateway.state = "FAILED"
    gemini_video.advance(gateway=gateway)
    gemini_video.advance(gateway=gateway)
    saved = stage_row(db, asset.id)
    assert saved.status == "failed"
    assert saved.safe_error == "Gemini could not process the video file."
    assert gateway.uploads == 1 and gateway.analyses == 0
    assert db.get(CreativeAnalysis, asset.id).data["summary"] == "Kept."


def test_unreadable_analysis_keeps_tokens_and_the_report(db, monkeypatch):
    monkeypatch.setattr(gemini_api, "pricing_day", lambda: date(2026, 12, 12))
    asset = video_asset(db)
    gemini_video.queue(db, asset)
    gateway = FakeGemini()
    gateway.state = "ACTIVE"
    gateway.text = "not json"
    gemini_video.advance(gateway=gateway)
    gemini_video.advance(gateway=gateway)
    gateway.interaction_status = "completed"
    gemini_video.advance(gateway=gateway)
    saved = stage_row(db, asset.id)
    assert saved.status == "failed"
    assert saved.safe_error == "Gemini returned a response that could not be read."
    usage = db.query(ApiUsage).filter_by(provider="gemini").one()
    assert usage.status == "failed" and usage.input_tokens == 1000 and usage.output_tokens == 500
    assert usage.estimated_cost == 0.002625
    assert db.get(CreativeAnalysis, asset.id).data["summary"] == "Kept."
    gemini_video.advance(gateway=gateway)
    assert gateway.uploads == 1 and gateway.analyses == 1


def test_a_missing_key_fails_the_stage_without_calling_gemini(db, monkeypatch):
    asset = video_asset(db)
    gemini_video.queue(db, asset)

    def explode(**_kwargs):
        raise AssertionError("Gemini client was constructed")

    monkeypatch.setattr(gemini_api.genai, "Client", explode)
    gemini_video.advance()
    saved = stage_row(db, asset.id)
    assert saved.status == "failed"
    assert saved.safe_error == "A Gemini API key is not configured."
    assert saved.remote_id == ""
    assert db.get(CreativeAnalysis, asset.id).data["summary"] == "Kept."


def test_idle_tick_uploads_nothing():
    gateway = FakeGemini()
    gateway.block_upload = True
    assert gemini_video.advance(gateway=gateway) is None
    assert gateway.uploads == 0 and gateway.gets == 0 and gateway.analyses == 0


def test_a_new_video_is_queued_for_twelvelabs_before_groq(db):
    from tests.test_video_analysis import queue_video, speech

    config_store.put(db, "twelvelabs_api_key", "tlk-test-key-not-real")
    db.commit()
    asset = queue_video(db, audio=True)
    db.query(AnalysisStage).filter_by(asset_id=asset.id, stage="twelvelabs").delete()
    db.commit()
    analysis.process_next(
        transcribe=speech, complete=lambda _messages: (_ for _ in ()).throw(AssertionError("groq")),
    )
    db.expire_all()
    assert db.get(Asset, asset.id).analysis_status == "waiting"
    assert db.query(AnalysisStage).filter_by(asset_id=asset.id, stage="twelvelabs").count() == 1
    assert db.query(ApiUsage).filter_by(provider="groq").count() == 0


def test_creatives_tick_advances_one_twelvelabs_stage_after_groq(monkeypatch):
    from app import worker

    calls = {"groq": 0, "twelvelabs": 0}
    monkeypatch.setattr(worker.folders, "scan", lambda _db: None)

    def process_next():
        calls["groq"] += 1
        return 5 if calls["groq"] == 1 else None

    monkeypatch.setattr(worker.analysis, "process_next", process_next)
    monkeypatch.setattr(
        worker.twelvelabs_video, "advance",
        lambda: calls.__setitem__("twelvelabs", calls["twelvelabs"] + 1) or 9,
    )
    worker.creatives_tick()
    assert calls["groq"] == 1 and calls["twelvelabs"] == 1


def test_failed_and_cancelled_interactions_stop_without_another_submission(db):
    asset = video_asset(db)
    gemini_video.queue(db, asset)
    gateway = FakeGemini()
    gateway.state = "ACTIVE"
    gemini_video.advance(gateway=gateway)
    gemini_video.advance(gateway=gateway)
    gateway.interaction_status = "failed"
    gemini_video.advance(gateway=gateway)
    saved = stage_row(db, asset.id)
    assert saved.status == "failed"
    assert saved.safe_error == "Gemini could not complete the video reading."
    assert saved.result["interaction_id"] == "interactions/reading-1"
    assert db.get(CreativeAnalysis, asset.id).data["summary"] == "Kept."
    gemini_video.advance(gateway=gateway)
    assert gateway.analyses == 1

    saved.status = "pending"
    saved.result = {**saved.result, "interaction_status": "in_progress"}
    db.commit()
    gateway.interaction_status = "cancelled"
    gemini_video.advance(gateway=gateway)
    assert stage_row(db, asset.id).safe_error == "Gemini cancelled the video reading."
    assert gateway.analyses == 1


def test_restart_resumes_the_existing_interaction(db):
    asset = video_asset(db)
    gemini_video.queue(db, asset)
    gateway = FakeGemini()
    gateway.state = "ACTIVE"
    gemini_video.advance(gateway=gateway)
    gemini_video.advance(gateway=gateway)
    saved = stage_row(db, asset.id)
    saved.status = "running"
    db.commit()
    gemini_video.release_interrupted(db)
    gateway.interaction_status = "in_progress"
    gemini_video.advance(gateway=gateway)
    assert gateway.analyses == 1 and gateway.fetches == 1 and gateway.uploads == 1
    assert stage_row(db, asset.id).result["interaction_id"] == "interactions/reading-1"
    gateway.interaction_status = "completed"
    gemini_video.advance(gateway=gateway)
    assert gateway.analyses == 1 and stage_row(db, asset.id).status == "ready"


def test_restart_keeps_gemini_uncertainty_but_read_again_queues_twelvelabs(db):
    asset = video_asset(db)
    stage = gemini_video.queue(db, asset)
    stage.remote_id = "files/kept"
    stage.status = "running"
    stage.result = {**stage.result, "phase": "submitting", "submission_label": f"stage-{stage.id}"}
    db.commit()

    gemini_video.release_interrupted(db)
    saved = stage_row(db, asset.id)
    assert saved.status == "failed"
    assert gemini_video.submission_uncertain(saved)
    assert saved.safe_error == gemini_video.UNCERTAIN_SUBMISSION_MESSAGE

    gateway = FakeGemini()
    assert gemini_video.advance(gateway=gateway) is None
    assert gateway.analyses == 0

    analysis.request(db, asset)
    db.expire_all()
    assert db.get(Asset, asset.id).analysis_status == "pending"
    assert db.get(CreativeAnalysis, asset.id).data["summary"] == "Kept."
    assert stage_row(db, asset.id).status == "failed" and gemini_video.submission_uncertain(stage_row(db, asset.id))
    assert gemini_video.advance(gateway=gateway) is None
    assert gateway.analyses == 0


def test_create_timeout_marks_the_interaction_outcome_uncertain_without_retrying(db):
    asset = video_asset(db)
    gemini_video.queue(db, asset)
    gateway = FakeGemini()
    gateway.state = "ACTIVE"
    request = httpx.Request("POST", "https://example.invalid/interactions")
    gateway.fail_analyse = interaction_errors.APITimeoutError(request)

    gemini_video.advance(gateway=gateway)  # upload
    gemini_video.advance(gateway=gateway)  # processing + create
    saved = stage_row(db, asset.id)
    assert saved.status == "failed" and gemini_video.submission_uncertain(saved)
    assert gateway.analyses == 1
    diagnostic = saved.result["latest_provider_error"]
    assert diagnostic["operation"] == "interactions.create"
    assert diagnostic["request_may_have_been_accepted"] is True
    assert diagnostic["manual_investigation_required"] is True
    assert diagnostic["exception_class"] == "APITimeoutError"
    assert KEY not in str(saved.result["provider_errors"])
    gemini_video.advance(gateway=gateway)
    assert gateway.analyses == 1


@pytest.mark.parametrize("failure", [
    ValueError("invalid request construction"),
    TypeError("invalid request argument"),
    ValidationError.from_exception_data("CreateRequest", [{
        "type": "int_parsing", "loc": ("value",), "input": "invalid",
    }]),
    gemini_video.GeminiError("Gemini request failed"),
    gemini_api.GeminiConfigError("configuration error"),
    httpx.ConnectError("connection lost", request=httpx.Request(
        "POST", "https://example.invalid/interactions",
    )),
])
def test_ambiguous_create_exceptions_are_uncertain_and_never_resubmitted(db, failure):
    asset = video_asset(db)
    gemini_video.queue(db, asset)
    gateway = FakeGemini()
    gateway.state = "ACTIVE"
    gateway.fail_analyse = failure

    gemini_video.advance(gateway=gateway)
    gemini_video.advance(gateway=gateway)

    saved = stage_row(db, asset.id)
    assert saved.status == "failed"
    assert gemini_video.submission_uncertain(saved)
    assert saved.result["submission_state"] == "uncertain"
    assert saved.result["latest_provider_error"]["request_may_have_been_accepted"] is True
    assert saved.result["latest_provider_error"]["manual_investigation_required"] is True
    assert gateway.analyses == 1
    gemini_video.advance(gateway=gateway)
    assert gateway.analyses == 1


def test_status_code_without_provider_response_is_not_a_confirmed_rejection():
    class StatusOnlyError(Exception):
        code = 400

    error = StatusOnlyError("local error")
    assert gemini_video._submission_rejected(error) is False
    assert gemini_video._submission_outcome_unknown(error) is True


def test_operator_found_interaction_recovers_by_polling_without_resubmission(db):
    asset = video_asset(db)
    stage = gemini_video.queue(db, asset)
    stage.remote_id = "files/kept"
    stage.status = "running"
    stage.result = {**stage.result, "phase": "submitting", "submission_label": f"stage-{stage.id}"}
    db.commit()
    gemini_video.release_interrupted(db)

    with pytest.raises(ValueError):
        gemini_video.resolve_uncertain_submission(stage.id)
    assert gemini_video.resolve_uncertain_submission(stage.id, interaction_id="interactions/found")
    gateway = FakeGemini()
    gateway.fetch = lambda interaction_id: setattr(gateway, "last_fetch", interaction_id) or gemini_video.ModelReply(
        "", interaction_id=interaction_id, status="in_progress",
    )
    gemini_video.advance(gateway=gateway)
    assert gateway.last_fetch == "interactions/found"
    assert gateway.analyses == 0 and gateway.fetches == 0


def test_operator_confirmed_absence_is_required_before_a_new_submission(db):
    asset = video_asset(db)
    stage = gemini_video.queue(db, asset)
    stage.remote_id = "files/kept"
    stage.status = "running"
    stage.result = {**stage.result, "phase": "submitting", "submission_label": f"stage-{stage.id}"}
    db.commit()
    gemini_video.release_interrupted(db)
    assert gemini_video.resolve_uncertain_submission(stage.id, provider_confirmed_absent=True)

    gateway = FakeGemini()
    gateway.state = "ACTIVE"
    gateway.remote = gemini_video.RemoteFile(
        name="files/kept", uri="https://example.invalid/files/kept", state="ACTIVE",
        display_name=gemini_video.display_name_for(stage.file_sha256), mime_type="video/mp4",
    )
    gemini_video.advance(gateway=gateway)
    assert gateway.analyses == 1
    assert stage_row(db, asset.id).result["interaction_id"] == "interactions/reading-1"


def test_auth_window_timeout_does_not_reject_the_key_before_status_is_read(db):
    asset = video_asset(db)
    gemini_video.queue(db, asset)
    gateway = FakeGemini()
    gateway.state = "ACTIVE"
    gemini_video.advance(gateway=gateway)
    gemini_video.advance(gateway=gateway)
    gateway.fail_fetch = errors.ClientError(401, {"error": {
        "code": 401, "status": "UNAUTHENTICATED", "message": f"Request had an invalid authentication credential. {KEY}",
    }})
    gemini_video.advance(gateway=gateway)
    saved = stage_row(db, asset.id)
    assert saved.status == "pending"
    assert saved.result["interaction_id"] == "interactions/reading-1"
    assert saved.safe_error == "Gemini did not respond in time."
    assert "API key was rejected" not in saved.safe_error
    assert KEY not in saved.safe_error
    gateway.fail_fetch = None
    gateway.interaction_status = "completed"
    gemini_video.advance(gateway=gateway)
    assert gateway.analyses == 1
    assert stage_row(db, asset.id).status == "ready"


def test_reused_remote_file_keeps_its_original_creation_and_expiry(db):
    asset = video_asset(db)
    stage = gemini_video.queue(db, asset)
    created = (utcnow() - timedelta(hours=10)).replace(microsecond=0)
    gateway = FakeGemini()
    gateway.remote = gemini_video.RemoteFile(
        name="files/existing", uri="https://generativelanguage.googleapis.com/v1beta/files/existing",
        state="PROCESSING", display_name=gemini_video.display_name_for(stage.file_sha256), mime_type="video/mp4",
        create_time=created,
    )
    gemini_video.advance(gateway=gateway)
    saved = stage_row(db, asset.id)
    assert gateway.uploads == 0
    assert saved.result["uploaded_at"] == created.isoformat(timespec="seconds")
    assert saved.result["expires_at"] == (created + timedelta(hours=48)).isoformat(timespec="seconds")


def test_mov_mime_type_matches_the_video_guide(tmp_path):
    assert gemini_video.mime_type_for(tmp_path / "clip.mp4") == "video/mp4"
    assert gemini_video.mime_type_for(tmp_path / "clip.mov") == "video/mov"
    assert gemini_video.mime_type_for(tmp_path / "clip.MOV") == "video/mov"


def _interaction_status(status, message, body=None):
    request = SimpleNamespace(headers={"Authorization": f"Bearer {KEY}"})
    response = SimpleNamespace(status_code=status, request=request)
    classes = {
        400: interaction_errors.BadRequestError,
        401: interaction_errors.AuthenticationError,
        403: interaction_errors.PermissionDeniedError,
        429: interaction_errors.RateLimitError,
        500: interaction_errors.InternalServerError,
    }
    return classes[status](message, response=response, body=body if body is not None else {"error": message})


def test_interaction_errors_use_safe_messages_and_are_not_retried():
    secret = f"raw provider body {KEY} Authorization Bearer"
    bad = _interaction_status(400, secret)
    denied = _interaction_status(401, f"API key not valid. {KEY}")
    forbidden = _interaction_status(403, secret)
    limited = _interaction_status(429, "Too many requests.")
    quota = _interaction_status(429, f"Quota exceeded for {KEY}")
    server = _interaction_status(500, secret)
    request = SimpleNamespace(headers={"Authorization": f"Bearer {KEY}"})
    timed_out = interaction_errors.APITimeoutError(request)
    offline = interaction_errors.APIConnectionError(message=secret, request=request)

    cases = (
        (bad, "Gemini returned an error."),
        (denied, "The Gemini API key was rejected."),
        (forbidden, "The Gemini API key was rejected."),
        (limited, "Gemini rate limit reached. The request can be tried again later."),
        (quota, "Gemini quota is exhausted."),
        (server, "Gemini returned an error."),
        (timed_out, "Gemini did not respond in time."),
        (offline, "Gemini could not be reached."),
    )
    for exc, message in cases:
        text = gemini_api.describe_failure(exc)
        assert text == message
        assert KEY not in text and "Bearer" not in text and "raw provider" not in text
        assert gemini_api.is_retryable(exc) is False
    assert gemini_api.status_code_of(bad) == 400
    assert gemini_api.status_code_of(server) == 500
    assert gemini_api.status_code_of(timed_out) is None
    assert gemini_api.is_retryable(httpx.TimeoutException("slow")) is True


def test_interaction_failure_log_omits_the_provider_body(caplog):
    secret = f"raw body {KEY} Authorization Bearer"
    exc = _interaction_status(400, secret)
    with caplog.at_level(logging.WARNING, logger="app.services.gemini_video"):
        gemini_video._log_remote_failure(4, {"asset_id": 172}, exc)
    text = caplog.text
    assert "asset=172" in text and "stage=4" in text
    assert "error=BadRequestError" in text and "status=400" in text
    assert KEY not in text and "Bearer" not in text and "raw body" not in text


@pytest.mark.parametrize("source", ["body", "details", "response.json"])
def test_error_diagnostic_extracts_all_supported_provider_body_sources(source):
    body = {"error": {
        "code": "INVALID_ARGUMENT",
        "message": "The request was rejected.",
        "details": [{"field": "input"}],
    }}
    error = RuntimeError("provider failure")
    if source == "body":
        error.body = body
        error.code = 400
    elif source == "details":
        error.details = body
        error.code = 400
    else:
        error.response = SimpleNamespace(status_code=400, json=lambda: body)

    diagnostic = gemini_api.error_diagnostic(
        error,
        operation="interactions.create",
        request_stage="interact",
        asset_id=274,
        attempt=2,
        request_may_have_been_accepted=False,
        manual_investigation_required=False,
    )

    assert diagnostic["provider_message"] == "The request was rejected."
    assert diagnostic["provider_error_code"] == "INVALID_ARGUMENT"
    assert diagnostic["provider_details"] == [{"field": "input"}]
    assert diagnostic["provider_body"]["error"]["message"] == "The request was rejected."


def test_error_diagnostic_redacts_secrets_and_bounds_provider_data():
    access_token = "ya29." + ("A" * 24)
    password = "sensitive-password-value"
    x_api_key = "alternate-api-key-value"
    secret_key = "private-signing-key-value"
    nested = {"value": "leaf"}
    for _ in range(12):
        nested = {"nested": nested}
    body = {"error": {
        "message": f"Invalid key {KEY}",
        "details": {
            "api_key": KEY,
            "x-api-key": x_api_key,
            "access_token": access_token,
            "password": password,
            "secret_key": secret_key,
            "nested": nested,
            "items": [{"text": "x" * 500} for _ in range(100)],
        },
    }}
    error = RuntimeError("provider failure")
    error.body = body
    error.code = 400

    diagnostic = gemini_api.error_diagnostic(
        error,
        operation="interactions.create",
        request_stage="interact",
        asset_id=274,
        attempt=2,
        request_may_have_been_accepted=False,
        manual_investigation_required=False,
    )
    serialized = json.dumps(diagnostic)

    assert KEY not in serialized
    assert x_api_key not in serialized
    assert access_token not in serialized
    assert password not in serialized
    assert secret_key not in serialized
    assert len(diagnostic["provider_message"]) <= gemini_api._DIAGNOSTIC_STRING_LIMIT
    assert len(json.dumps(diagnostic["provider_body"])) <= gemini_api._DIAGNOSTIC_BODY_LIMIT
    assert len(serialized) < gemini_api._DIAGNOSTIC_BODY_LIMIT * 3
    assert diagnostic["provider_body"] == {"truncated": True, "body_omitted": True}


def test_error_diagnostic_extraction_failure_does_not_mask_provider_error():
    class BrokenResponse:
        status_code = 502

        def json(self):
            raise RuntimeError("decoder failed")

    class BrokenProviderError(Exception):
        @property
        def body(self):
            raise RuntimeError("body unavailable")

        @property
        def details(self):
            raise RuntimeError("details unavailable")

        response = BrokenResponse()

    diagnostic = gemini_api.error_diagnostic(
        BrokenProviderError("provider failure"),
        operation="interactions.create",
        request_stage="interact",
        asset_id=274,
        attempt=2,
        request_may_have_been_accepted=True,
        manual_investigation_required=True,
    )

    assert diagnostic["exception_class"] == "BrokenProviderError"
    assert diagnostic["http_status"] == 502
    assert diagnostic["provider_body"] is None


@pytest.mark.parametrize("source", ["exception.body", "response.content"])
def test_oversized_serialized_provider_body_is_omitted(source):
    error = RuntimeError("provider failure")
    if source == "exception.body":
        error.body = "x" * (gemini_api._DIAGNOSTIC_BODY_LIMIT + 1)
    else:
        class OversizedResponse:
            status_code = 400
            content = b"x" * (gemini_api._DIAGNOSTIC_BODY_LIMIT + 1)

            def json(self):
                pytest.fail("oversized response body must not be parsed")

        error.response = OversizedResponse()

    diagnostic = gemini_api.error_diagnostic(
        error,
        operation="interactions.create",
        request_stage="interact",
        asset_id=274,
        attempt=2,
        request_may_have_been_accepted=False,
        manual_investigation_required=False,
    )

    assert diagnostic["provider_body"] == {"truncated": True, "body_omitted": True}
    assert len(json.dumps(diagnostic["provider_body"])) <= gemini_api._DIAGNOSTIC_BODY_LIMIT


def test_a_failed_interaction_is_not_submitted_again(db, caplog):
    asset = video_asset(db)
    gemini_video.queue(db, asset)
    gateway = FakeGemini()
    gateway.state = "ACTIVE"
    provider_body = {"error": {
        "code": 400,
        "status": "INVALID_ARGUMENT",
        "message": f"invalid response schema {KEY}",
        "details": [{"field": "response_schema", "api_key": KEY}],
    }}
    gateway.fail_analyse = _interaction_status(
        400, f"invalid argument {KEY}", body=provider_body,
    )
    gemini_video.advance(gateway=gateway)
    gemini_video.advance(gateway=gateway)
    saved = stage_row(db, asset.id)
    assert saved.status == "failed"
    assert saved.safe_error == "Gemini returned an error."
    assert not saved.result.get("interaction_id")
    assert KEY not in saved.safe_error and KEY not in caplog.text
    assert "Authorization" not in caplog.text
    diagnostic = saved.result["latest_provider_error"]
    assert diagnostic["http_status"] == 400
    assert diagnostic["provider_error_code"] == "INVALID_ARGUMENT"
    assert diagnostic["provider_message"].startswith("invalid response schema")
    assert diagnostic["provider_details"][0]["api_key"] == "[REDACTED]"
    assert diagnostic["request_may_have_been_accepted"] is False
    assert diagnostic["manual_investigation_required"] is False
    assert KEY not in str(saved.result["provider_errors"])
    gemini_video.advance(gateway=gateway)
    assert gateway.analyses == 1 and gateway.uploads == 1
    assert db.get(CreativeAnalysis, asset.id).data["summary"] == "Kept."


def test_provider_diagnostic_survives_fresh_session_without_mutating_legacy_stage(db):
    asset = video_asset(db)
    stage = gemini_video.queue(db, asset)
    gateway = FakeGemini()
    gateway.state = "ACTIVE"
    gateway.fail_analyse = _interaction_status(400, "Invalid request.", body={
        "error": {"code": 400, "message": "Invalid request.", "details": [{"field": "input"}]},
    })
    gemini_video.advance(gateway=gateway)
    gemini_video.advance(gateway=gateway)

    before = stage_row(db, asset.id).result
    assert before["latest_provider_error"]["provider_message"] == "Invalid request."
    analysis.request(db, asset)

    with gemini_video.SessionLocal() as fresh:
        persisted = fresh.get(AnalysisStage, stage.id)
        assert persisted is not None
        assert persisted.result["provider_errors"] == before["provider_errors"]
        assert persisted.result["latest_provider_error"] == before["latest_provider_error"]
        assert "resubmission_authorized" not in persisted.result


def test_legacy_gemini_submission_uncertainty_does_not_block_twelvelabs_read_again(db):
    asset = video_asset(db)
    stage = gemini_video.queue(db, asset)
    stage.status = "failed"
    stage.remote_id = "files/active"
    stage.result = {
        **stage.result,
        "phase": "interact",
        "submission_started_at": utcnow().isoformat(timespec="seconds"),
    }
    db.commit()
    gateway = FakeGemini()

    assert "submission_attempts" not in stage.result
    assert gemini_video.submission_uncertain(stage)
    analysis.request(db, asset)
    assert asset.analysis_status == "pending"
    with pytest.raises(ValueError):
        gemini_video.resolve_uncertain_submission(stage.id)
    assert gemini_video.advance(gateway=gateway) is None
    assert gateway.analyses == 0
    assert "resubmission_authorized" not in stage_row(db, asset.id).result


def test_confirmed_legacy_rejection_starts_a_new_provider_only_after_read_again(db):
    asset = video_asset(db)
    gemini_video.queue(db, asset)
    gateway = FakeGemini()
    gateway.state = "ACTIVE"
    gateway.fail_analyse = _interaction_status(400, "Invalid request.")
    gemini_video.advance(gateway=gateway)
    gemini_video.advance(gateway=gateway)
    saved = stage_row(db, asset.id)
    assert saved.status == "failed"
    assert saved.result["submission_state"] == "rejected"

    config_store.put(db, "twelvelabs_api_key", "tlk-test-key-not-real")
    db.commit()
    analysis.request(db, asset)
    assert analysis._prepare_twelvelabs(db, asset, duration_seconds=2.0) == "waiting"
    legacy = stage_row(db, asset.id)
    assert legacy.status == "failed"
    assert legacy.result["submission_state"] == "rejected"
    assert "resubmission_authorized" not in legacy.result
    assert db.query(AnalysisStage).filter_by(asset_id=asset.id, stage="twelvelabs").count() == 1
    assert gemini_video.advance(gateway=gateway) is None
    assert gateway.analyses == 1


def test_uncertain_legacy_gemini_stage_stays_preserved_during_new_read(db):
    asset = video_asset(db)
    stage = gemini_video.queue(db, asset)
    stage.status = "failed"
    stage.result = {
        **stage.result,
        "phase": "submission_uncertain",
        "submission_state": "uncertain",
        "submission_attempts": 1,
        "submission_started_at": utcnow().isoformat(timespec="seconds"),
    }
    db.commit()
    gateway = FakeGemini()
    analysis.request(db, asset)
    assert asset.analysis_status == "pending"
    saved = stage_row(db, asset.id)
    assert saved.status == "failed"
    assert gemini_video.submission_uncertain(saved)
    assert "resubmission_authorized" not in saved.result
    assert gemini_video.advance(gateway=gateway) is None
    assert gateway.analyses == 0


def test_api_read_again_is_independent_of_uncertain_historical_gemini_stage(db):
    asset = video_asset(db)
    config_store.put(db, "gemini_model", gemini_api.DEFAULT_MODEL)
    stage = gemini_video.queue(db, asset)
    stage.status = "failed"
    stage.remote_id = "files/kept"
    stage.result = {
        **stage.result,
        "phase": "submission_uncertain",
        "submission_state": "uncertain",
        "submission_uncertain": True,
        "submission_attempts": 1,
        "submission_started_at": utcnow().isoformat(timespec="seconds"),
    }
    db.commit()

    with TestClient(app) as client:
        assert client.post("/api/auth/login", json={"password": "test-password"}).status_code == 200
        response = client.post(f"/api/config/assets/{asset.id}/analyse")
    assert response.status_code == 200
    db.expire_all()
    assert db.get(Asset, asset.id).analysis_status == "pending"
    assert stage_row(db, asset.id).status == "failed"


def test_a_stale_running_stage_is_polled_again_and_a_live_one_is_not(db):
    asset = video_asset(db)
    stage = gemini_video.queue(db, asset)
    stage.status = "running"
    stage.remote_id = "files/kept"
    stage.updated_at = utcnow() - timedelta(minutes=11)
    db.commit()
    assert gemini_video.release_stale(db) == 1
    db.expire_all()
    saved = db.get(AnalysisStage, stage.id)
    assert saved.status == "pending" and saved.remote_id == "files/kept"
    saved.status = "running"
    saved.updated_at = utcnow()
    db.commit()
    assert gemini_video.release_stale(db) == 0
    db.expire_all()
    assert db.get(AnalysisStage, stage.id).status == "running"


def test_a_waiting_asset_is_told_which_gemini_step_is_running(db):
    asset = video_asset(db)
    asset.analysis_status = "waiting"
    asset.analysis_error = "Waiting for visual evidence"
    db.commit()
    gemini_video._note_progress(db, asset.id, "pending", {"phase": "upload"})
    db.commit()
    db.expire_all()
    assert db.get(Asset, asset.id).analysis_error == "Uploading the video to Gemini."
    gemini_video._note_progress(db, asset.id, "pending", {"phase": "poll"})
    db.commit()
    db.expire_all()
    assert db.get(Asset, asset.id).analysis_error == "Gemini is processing the video."
    gemini_video._note_progress(db, asset.id, "pending", {"phase": "interact", "interaction_id": "interactions/1"})
    db.commit()
    db.expire_all()
    assert db.get(Asset, asset.id).analysis_error == "Gemini is reading the visuals."
    gemini_video._note_progress(db, asset.id, "ready", {"phase": "done"})
    db.commit()
    db.expire_all()
    assert db.get(Asset, asset.id).analysis_error == "Gemini is reading the visuals."


def test_gemini_settings_are_not_exposed_by_active_configuration():
    with TestClient(app) as client:
        assert client.post("/api/auth/login", json={"password": "test-password"}).status_code == 200
        saved = client.put("/api/config", json={"gemini_model": "gemini-3.6-flash", "gemini_api_key": KEY})
        assert saved.status_code == 200
        body = saved.json()["settings"]
        assert "gemini_model" not in body and "gemini_configured" not in body
        assert "gemini_api_key" not in body and "video_analysis_mode" not in body
        assert KEY not in saved.text
