"""TwelveLabs visual evidence. All provider calls use local fakes."""

import json
import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest

from app.db import SessionLocal
from app.models import AnalysisStage, Asset, CreativeAnalysis, utcnow
from app.services import config_store, storage, twelvelabs_video as twelve


def video_asset(db, payload=b"video-bytes-for-twelvelabs"):
    token = uuid.uuid4().hex[:12]
    path = storage.stem_for("folders", token).with_suffix(".mp4")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    asset = Asset(
        platform="meta", external_id=f"twelvelabs-{token}", kind="video", source="folder",
        ref_code="FZ-0001", analysis_status="done", preview_only=False, file_path=storage.relative(path),
    )
    db.add(asset)
    db.commit()
    db.add(CreativeAnalysis(asset_id=asset.id, model="qwen/qwen3.8-27b", data={
        "summary": "Kept.", "transcript": "Saved test transcript.", "duration_seconds": 2.0,
        "transcript_sha256": twelve.file_digest(path),
    }))
    db.commit()
    return asset


def observation(**overrides):
    value = {
        "timestamp": "00:00:01.000",
        "scene": "A person holds a phone.",
        "visible": "One person and a phone.",
        "on_screen_text": "none visible",
        "branding": "none visible",
        "product_or_interface": "A phone screen is visible.",
        "transition": "not established",
        "uncertainty": "Small text is unclear.",
    }
    value.update(overrides)
    return value


def evidence_json(**overrides):
    payload = {"observations": [observation()], "limitations": "Sampled visual reading."}
    payload.update(overrides)
    return json.dumps(payload)


class ProviderFailure(RuntimeError):
    def __init__(self, status_code=None, body=None):
        super().__init__("provider error with no credentials")
        self.status_code = status_code
        self.body = body


class FakeTwelveLabs:
    def __init__(self):
        self.uploads = 0
        self.asset_reads = 0
        self.analyses = 0
        self.fetches = 0
        self.asset_status = "ready"
        self.task_status = "processing"
        self.task_data = evidence_json()
        self.task_error = None
        self.fail_upload = None
        self.fail_analyse = None
        self.fail_fetch = None
        self.last_analysis = None
        self.last_fetched = None

    def upload(self, path, filename, *, idempotency_key):
        self.uploads += 1
        if self.fail_upload:
            raise self.fail_upload
        return twelve.AssetReply("asset-1", "processing")

    def get_asset(self, asset_id):
        self.asset_reads += 1
        return twelve.AssetReply(asset_id, self.asset_status)

    def analyse(self, asset_id, *, custom_id, idempotency_key):
        self.analyses += 1
        self.last_analysis = {
            "asset_id": asset_id,
            "custom_id": custom_id,
            "idempotency_key": idempotency_key,
        }
        if self.fail_analyse:
            raise self.fail_analyse
        return twelve.TaskReply("task-1", "queued")

    def fetch(self, task_id):
        self.fetches += 1
        self.last_fetched = task_id
        if self.fail_fetch:
            raise self.fail_fetch
        if self.task_status in {"failed", "canceled"}:
            return twelve.TaskReply(task_id, self.task_status, error=self.task_error)
        finish_reason = "length" if self.task_status == "length" else "stop"
        return twelve.TaskReply(
            task_id, self.task_status, self.task_data, finish_reason,
        )


def queued_stage(db):
    asset = video_asset(db)
    stage = twelve.queue(db, asset, duration_seconds=2.0)
    return asset, storage.resolve(asset.file_path), stage


def run_to_task(gateway, stage_id):
    assert twelve.advance(gateway=gateway) == stage_id
    assert twelve.advance(gateway=gateway) == stage_id
    assert twelve.advance(gateway=gateway) == stage_id


def test_sdk_gateway_builds_documented_async_json_schema_request(db, monkeypatch):
    captured = {}

    class FakeClient:
        def __init__(self, **kwargs):
            captured["client"] = kwargs

            def create_upload(**args):
                captured["upload"] = args
                return SimpleNamespace(id="asset-1", status="processing")

            def create_task(**args):
                captured["create"] = args
                return SimpleNamespace(task_id="task-1", status="queued")

            self.assets = SimpleNamespace(
                create=create_upload,
                retrieve=lambda *_args, **_kwargs: SimpleNamespace(id="asset-1", status="ready"),
            )
            self.analyze_async = SimpleNamespace(tasks=SimpleNamespace(
                create=create_task,
                retrieve=lambda *_args, **_kwargs: SimpleNamespace(task_id="task-1", status="processing"),
            ))

    monkeypatch.setattr(twelve, "TwelveLabs", FakeClient)
    monkeypatch.delenv("TWELVELABS_BASE_URL", raising=False)
    config_store.put(db, "twelvelabs_api_key", "tlk-test-secret-never-printed")
    db.commit()
    gateway = twelve.SdkGateway(db)
    _asset, path, _stage = queued_stage(db)
    gateway.upload(path, "metabot-test.mp4", idempotency_key="asset-key")
    gateway.analyse("asset-1", custom_id="metabot-test", idempotency_key="analysis-key")

    assert captured["client"]["base_url"] == twelve.SDK_BASE_URL
    assert captured["client"]["follow_redirects"] is False
    upload = captured["upload"]
    filename, file_handle, content_type = upload["file"]
    assert upload["method"] == "direct" and filename == "metabot-test.mp4"
    assert file_handle.name == str(path) and file_handle.closed
    assert content_type == "video/mp4" and upload["filename"] == filename
    assert upload["request_options"]["max_retries"] == 0
    create = captured["create"]
    assert create["model_name"] == "pegasus1.6"
    assert create["video"].asset_id == "asset-1"
    assert create["analysis_mode"] == "general" and create["temperature"] == 0
    assert create["response_format"].type == "json_schema"
    schema = create["response_format"].json_schema["schema"]
    assert schema == twelve.RESPONSE_SCHEMA
    timestamp_schema = schema["properties"]["observations"]["items"]["properties"]["timestamp"]
    assert timestamp_schema == {
        "type": "string",
        "pattern": r"^\d{2}:[0-5]\d:[0-5]\d\.\d{3}$",
    }

    def assert_standard_json_schema_types(node):
        if isinstance(node, dict):
            if "type" in node:
                value = node["type"]
                allowed = {"array", "boolean", "integer", "null", "number", "object", "string"}
                assert value in allowed or (isinstance(value, list) and set(value) <= allowed)
            for child in node.values():
                assert_standard_json_schema_types(child)
        elif isinstance(node, list):
            for child in node:
                assert_standard_json_schema_types(child)

    assert_standard_json_schema_types(schema)
    assert create["request_options"]["max_retries"] == 0
    assert create["request_options"]["additional_headers"]["Idempotency-Key"] == "analysis-key"
    assert "background" not in create


def test_async_asset_and_analysis_polling_produces_validated_timestamped_evidence(db):
    _asset, _path, stage = queued_stage(db)
    gateway = FakeTwelveLabs()

    run_to_task(gateway, stage.id)
    assert gateway.uploads == 1 and gateway.asset_reads == 1 and gateway.analyses == 1
    db.refresh(stage)
    assert stage.status == "pending" and stage.remote_id == "task-1"
    assert stage.result["phase"] == "analysis_poll"

    gateway.task_status = "ready"
    assert twelve.advance(gateway=gateway) == stage.id
    db.refresh(stage)
    assert stage.status == "ready"
    assert stage.result["observations"][0]["timestamp"] == "00:00:01.000"
    assert stage.result["sampling_note"]
    assert gateway.last_fetched == "task-1"


@pytest.mark.parametrize("timestamp", [
    "", "unknown", "00:00:03.000", "00:99:01.000", "00:00:01", "00:01.000",
    "0:00:01.000", "00:00:60.000", "00:00:01.000-00:00:00.999",
])
def test_invalid_or_out_of_range_timestamps_are_rejected(timestamp):
    with pytest.raises(twelve.TwelveLabsError):
        twelve.parse_evidence(evidence_json(observations=[observation(timestamp=timestamp)]), 2.0)


def test_timestamp_ranges_require_complete_ordered_in_duration_values():
    parsed = twelve.parse_evidence(evidence_json(observations=[observation(
        timestamp="00:00:01.000-00:00:02.000",
    )]), 2.0)
    assert parsed["observations"][0]["timestamp"] == "00:00:01.000-00:00:02.000"
    for timestamp in (
        "00:00:02.000-00:00:01.000", "00:00:01.000-00:00:02.001", "uncertain",
    ):
        with pytest.raises(twelve.TwelveLabsError):
            twelve.parse_evidence(evidence_json(observations=[observation(timestamp=timestamp)]), 2.0)


def test_retry_after_is_bounded_and_used_for_poll_retry_schedule(db, monkeypatch):
    from datetime import datetime

    _asset, _path, stage = queued_stage(db)
    monkeypatch.setattr(twelve.random, "uniform", lambda _low, _high: 1.0)

    class RateLimited(RuntimeError):
        status_code = 429
        response = SimpleNamespace(headers={"retry-after": "120"})

    assert twelve._retry_after_seconds(RateLimited()) == 120
    twelve._finish_poll_failure(stage.id, "analysis_poll", RateLimited(), "", SessionLocal)
    db.refresh(stage)
    scheduled = datetime.fromisoformat(stage.result["next_poll_at"])
    assert (scheduled - utcnow()).total_seconds() >= 119
    assert stage.result["poll_retries"] == 1
    assert stage.status == "pending"


def test_retry_after_http_date_and_invalid_value_are_handled(monkeypatch):
    from email.utils import format_datetime
    from datetime import datetime, timedelta, timezone

    class HasHeaders:
        response = SimpleNamespace(headers={})

    error = HasHeaders()
    error.response.headers["retry-after"] = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=90))
    assert 0 <= twelve._retry_after_seconds(error) <= 90
    error.response.headers["retry-after"] = "invalid"
    assert twelve._retry_after_seconds(error) is None
    monkeypatch.setattr(twelve.random, "uniform", lambda _low, _high: 1.0)
    assert twelve._poll_backoff_seconds(3) == 60


@pytest.mark.parametrize("status_code", [400, 429])
def test_confirmed_rejection_requires_one_explicit_retry_and_preserves_diagnostics(db, status_code):
    asset, _path, stage = queued_stage(db)
    gateway = FakeTwelveLabs()
    gateway.fail_upload = ProviderFailure(status_code, {"message": "invalid request"})
    twelve.advance(gateway=gateway)
    db.refresh(stage)
    assert stage.status == "failed"
    assert stage.result["submission_state"] == "confirmed_rejection"
    assert stage.result["diagnostics"]["asset_upload"]["status_code"] == status_code
    assert "invalid request" in stage.safe_error
    assert twelve.advance(gateway=gateway) is None
    assert gateway.uploads == 1

    twelve.authorize_read_again(db, asset)
    db.refresh(stage)
    assert stage.status == "pending" and stage.result["resubmission_authorized"] is True
    gateway.fail_upload = None
    twelve.advance(gateway=gateway)
    db.refresh(stage)
    assert stage.result["asset_upload_attempts"] == 2
    assert "resubmission_authorized" not in stage.result
    assert stage.result["diagnostics"]["asset_upload"]["status_code"] == status_code
    twelve.advance(gateway=gateway)
    assert gateway.uploads == 2


def test_create_timeout_is_uncertain_and_never_automatically_retried_after_restart(db):
    asset, _path, stage = queued_stage(db)
    gateway = FakeTwelveLabs()
    gateway.fail_upload = TimeoutError("request timed out")
    twelve.advance(gateway=gateway)
    db.refresh(stage)
    assert stage.status == "failed" and twelve.submission_uncertain(stage)
    assert stage.result["phase"] == "asset_upload_uncertain"
    with pytest.raises(twelve.TwelveLabsError, match="reconcile"):
        twelve.authorize_read_again(db, asset)
    assert twelve.advance(gateway=gateway) is None
    assert gateway.uploads == 1

    retry_asset, _retry_path, retry_stage = queued_stage(db)
    retry_result = dict(retry_stage.result)
    retry_result["asset_upload_started_at"] = utcnow().isoformat()
    retry_stage.result = retry_result
    retry_stage.status = "running"
    db.commit()
    assert twelve.release_interrupted(db) == 1
    db.refresh(retry_stage)
    assert retry_stage.status == "failed" and twelve.submission_uncertain(retry_stage)
    assert twelve.advance(gateway=gateway) is None
    assert gateway.uploads == 1


def test_connection_failure_during_analysis_create_is_uncertain(db):
    _asset, _path, stage = queued_stage(db)
    gateway = FakeTwelveLabs()
    assert twelve.advance(gateway=gateway) == stage.id
    assert twelve.advance(gateway=gateway) == stage.id
    db.refresh(stage)
    assert stage.result["phase"] == "analysis_submit"
    gateway.fail_analyse = ConnectionError("connection lost")
    twelve.advance(gateway=gateway)
    db.refresh(stage)
    assert stage.status == "failed" and twelve.submission_uncertain(stage)
    assert gateway.analyses == 1
    assert twelve.advance(gateway=gateway) is None
    assert gateway.analyses == 1


def test_restart_polls_saved_task_id_without_uploading_or_submitting_again(db):
    _asset, _path, stage = queued_stage(db)
    gateway = FakeTwelveLabs()
    run_to_task(gateway, stage.id)
    stage.status = "running"
    db.commit()
    assert twelve.release_interrupted(db) == 1
    db.refresh(stage)
    assert stage.status == "pending" and stage.remote_id == "task-1"
    assert stage.result["phase"] == "analysis_poll"

    gateway.task_status = "ready"
    twelve.advance(gateway=gateway)
    assert gateway.last_fetched == "task-1"
    assert gateway.uploads == 1 and gateway.analyses == 1


def test_failed_task_recovery_reuses_uploaded_asset(db):
    asset, _path, stage = queued_stage(db)
    gateway = FakeTwelveLabs()
    run_to_task(gateway, stage.id)
    gateway.task_status = "failed"
    gateway.task_error = {"message": "analysis could not finish"}
    twelve.advance(gateway=gateway)
    db.refresh(stage)
    assert stage.status == "failed"
    assert stage.result["submission_state"] == "confirmed_failure"
    assert stage.remote_id == "task-1"

    twelve.authorize_read_again(db, asset)
    db.refresh(stage)
    assert stage.status == "pending" and stage.remote_id == ""
    assert stage.result["asset_id"] == "asset-1"
    gateway.task_status = "processing"
    twelve.advance(gateway=gateway)
    assert gateway.uploads == 1 and gateway.analyses == 2
    assert gateway.last_analysis["asset_id"] == "asset-1"


def test_poll_network_failures_are_bounded_and_never_resubmit(db):
    _asset, _path, stage = queued_stage(db)
    gateway = FakeTwelveLabs()
    run_to_task(gateway, stage.id)
    gateway.fail_fetch = TimeoutError("read timed out")

    for _ in range(twelve.MAX_POLL_RETRIES + 1):
        db.refresh(stage)
        result = dict(stage.result or {})
        result["next_poll_at"] = "2000-01-01T00:00:00"
        stage.result = result
        db.commit()
        twelve.advance(gateway=gateway)

    db.refresh(stage)
    assert stage.status == "failed"
    assert stage.remote_id == "task-1"
    assert stage.result["submission_state"] == "poll_failed"
    assert stage.result["poll_retries"] == twelve.MAX_POLL_RETRIES
    assert gateway.fetches == twelve.MAX_POLL_RETRIES + 1
    assert gateway.uploads == 1 and gateway.analyses == 1


def test_atomic_claim_allows_only_one_concurrent_worker(db):
    _asset, _path, stage = queued_stage(db)
    barrier = Barrier(2)

    def claim():
        barrier.wait()
        return twelve._claim(stage.id)

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _index: claim(), range(2)))
    assert sorted(results) == [False, True]


def test_nonproduction_base_url_override_is_rejected_before_client_creation(db, monkeypatch):
    config_store.put(db, "twelvelabs_api_key", "tlk-test-secret")
    db.commit()
    monkeypatch.setenv("TWELVELABS_BASE_URL", "https://example.invalid/v1.3")
    with pytest.raises(twelve.TwelveLabsConfigError, match="base URL"):
        twelve.SdkGateway(db)
