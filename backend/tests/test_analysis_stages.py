"""Provider key storage and analysis stage records. No network calls."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.main import app
from app.models import AnalysisStage, Asset, CreativeAnalysis, Setting
from app.services import analysis, config_store, twelvelabs_video
from app.core import security
from tests.test_gemini_video import video_asset


GEMINI = "AIzaSy-test-gemini-key-not-real"
TWELVE = "tlk_test_twelvelabs_key_not_real"
OPENAI = "sk-openai-fixture-not-used"
GROQ = "gsk_groqfixturekeynotused"


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def signed_in(client):
    assert client.post("/api/auth/login", json={"password": "test-password"}).status_code == 200
    return client


def test_active_provider_settings_exclude_gemini_and_hide_twelvelabs(signed_in, db):
    response = signed_in.put("/api/config", json={"gemini_api_key": GEMINI, "twelvelabs_api_key": TWELVE})
    assert response.status_code == 200
    body = response.text
    settings = response.json()["settings"]
    assert GEMINI not in body and TWELVE not in body
    assert "gemini_api_key" not in settings
    assert "gemini_configured" not in settings and "gemini_model" not in settings
    assert "video_analysis_mode" not in settings
    assert "twelvelabs_api_key" not in settings
    assert db.get(Setting, "gemini_api_key") is None
    assert settings["twelvelabs_configured"] is True
    stored_twelve = db.get(Setting, "twelvelabs_api_key").value
    assert TWELVE not in stored_twelve
    assert config_store.get(db, "twelvelabs_api_key") == TWELVE

    signed_in.put("/api/config", json={"gemini_api_key": "", "twelvelabs_api_key": "••••kept"})
    assert config_store.get(db, "twelvelabs_api_key") == TWELVE
    again = signed_in.get("/api/config")
    assert GEMINI not in again.text and TWELVE not in again.text


def test_historical_gemini_setting_is_read_only_and_not_public(db, monkeypatch):
    real = config_store.get_settings()

    class Environment:
        twelvelabs_api_key = "env-twelvelabs-key-not-saved"
        openai_api_key = OPENAI
        groq_api_key = GROQ

        def __getattr__(self, name):
            return getattr(real, name)

    monkeypatch.setattr(config_store, "get_settings", lambda: Environment())
    assert config_store.get(db, "twelvelabs_api_key") == "env-twelvelabs-key-not-saved"
    db.add(Setting(key="gemini_api_key", value=security.encrypt(json.dumps(GEMINI))))
    db.commit()
    assert config_store.get(db, "gemini_api_key") == GEMINI
    public = config_store.public_settings(db)
    assert not any("gemini" in key.casefold() for key in public)
    assert "env-twelvelabs-key-not-saved" not in json.dumps(public)
    assert public["twelvelabs_configured"] is True

    from app.api.config import SettingsUpdate
    assert "gemini_api_key" not in SettingsUpdate.model_fields
    assert "gemini_model" not in SettingsUpdate.model_fields
    config_store.put(db, "openai_api_key", OPENAI)
    config_store.put(db, "groq_api_key", GROQ)
    db.commit()
    assert config_store.get(db, "gemini_api_key") == GEMINI


def test_uncertain_gemini_history_does_not_block_a_separate_twelvelabs_stage(db):
    asset = video_asset(db)
    asset.analysis_status = "failed"
    stage = AnalysisStage(
        asset_id=asset.id, file_sha256="a" * 64, stage="gemini", status="failed",
        remote_id="", model="legacy", content_key="legacy-uncertain",
        result={"phase": "submission_uncertain", "submission_state": "uncertain"}, safe_error="uncertain",
    )
    db.add(stage)
    config_store.put(db, "twelvelabs_api_key", "tlk_test_twelvelabs_key_not_real")
    db.commit()

    analysis.request(db, asset)
    db.refresh(asset)
    assert asset.analysis_status == "pending"

    outcome = analysis._prepare_twelvelabs(db, asset, duration_seconds=2.0)
    db.expire_all()
    assert outcome == "waiting"
    twelve_stage = db.query(AnalysisStage).filter_by(asset_id=asset.id, stage=twelvelabs_video.STAGE).one()
    assert twelve_stage.status == "pending" and not twelve_stage.remote_id
    saved_legacy = db.query(AnalysisStage).filter_by(asset_id=asset.id, stage="gemini").one()
    assert saved_legacy.status == "failed"
    assert saved_legacy.result["submission_state"] == "uncertain"
    assert saved_legacy.remote_id == ""


def _stage(asset_id, content_key="abc"):
    return AnalysisStage(
        asset_id=asset_id, file_sha256="a" * 64, stage="gemini", status="ready",
        remote_id="remote-1", model="gemini-test", content_key=content_key,
        result={"note": "kept"}, safe_error="",
    )


def test_stage_is_saved_and_a_duplicate_stage_is_rejected(db):
    asset = Asset(platform="meta", external_id="stage-asset", kind="video", source="folder")
    db.add(asset)
    db.commit()
    db.add(_stage(asset.id))
    db.commit()
    saved = db.query(AnalysisStage).one()
    assert saved.result == {"note": "kept"}
    assert saved.file_sha256 == "a" * 64
    assert saved.created_at is not None and saved.updated_at is not None

    db.add(_stage(asset.id, content_key="next"))
    db.commit()
    assert db.query(AnalysisStage).count() == 2

    db.add(_stage(asset.id))
    with pytest.raises(IntegrityError):
        db.commit()
    db.rollback()
    assert db.query(AnalysisStage).count() == 2


def test_migration_adds_the_stage_table_without_removing_usage(tmp_path):
    database = tmp_path / "migrate.db"
    env = os.environ.copy()
    env["DATABASE_URL"] = f"sqlite:///{database.as_posix()}"
    backend = Path(__file__).resolve().parents[1]

    def alembic(*args):
        completed = subprocess.run(
            [sys.executable, "-m", "alembic", *args],
            cwd=backend, env=env, check=True, capture_output=True, text=True,
        )
        return completed.stdout

    alembic("upgrade", "head")
    engine = create_engine(f"sqlite:///{database.as_posix()}")
    tables = set(inspect(engine).get_table_names())
    assert "analysis_stages" in tables and "api_usage" in tables and "creative_analyses" in tables
    columns = {column["name"] for column in inspect(engine).get_columns("analysis_stages")}
    assert {
        "asset_id", "file_sha256", "stage", "status", "remote_id", "model", "content_key",
        "result", "safe_error", "created_at", "updated_at",
    } <= columns
    uniques = inspect(engine).get_unique_constraints("analysis_stages")
    assert any(constraint["name"] == "uq_analysis_stage" for constraint in uniques)

    with Session(engine) as session:
        asset = Asset(platform="meta", external_id="migrated", kind="video", source="folder")
        session.add(asset)
        session.commit()
        session.add(_stage(asset.id))
        session.commit()
        session.add(_stage(asset.id))
        with pytest.raises(IntegrityError):
            session.commit()

    alembic("downgrade", "0005")
    remaining = set(inspect(engine).get_table_names())
    assert "analysis_stages" not in remaining
    assert "api_usage" in remaining and "creative_analyses" in remaining
