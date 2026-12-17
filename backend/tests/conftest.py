"""Tests always use a throwaway SQLite database, never the one in .env."""

import os
import shutil
import tempfile
from pathlib import Path

from cryptography.fernet import Fernet

_tmp = Path(tempfile.mkdtemp(prefix="metabot-tests-"))
# Set before any app import: environment variables take precedence over .env.
os.environ.update({
    "DATABASE_URL": f"sqlite:///{(_tmp / 'test.db').as_posix()}",
    "STORAGE_DIR": str(_tmp / "storage"),
    "SECRET_KEY": Fernet.generate_key().decode(),
    "ADMIN_PASSWORD": "test-password",
    "CREATIVES_DIR": str(_tmp / "creatives"),
    "MODELS_DIR": str(_tmp / "models"),
    "META_APP_ID": "", "META_APP_SECRET": "", "META_ACCESS_TOKEN": "", "META_AD_ACCOUNT_ID": "",
    "OPENAI_API_KEY": "", "OPENAI_MODEL": "",
    "GROQ_API_KEY": "", "GROQ_MODEL": "",
    "GEMINI_API_KEY": "", "GEMINI_MODEL": "", "TWELVELABS_API_KEY": "",
})

import pytest  # noqa: E402

from app.db import Base, SessionLocal, engine  # noqa: E402
from app import models  # noqa: E402,F401

assert engine.dialect.name == "sqlite"


@pytest.fixture(autouse=True)
def schema():
    shutil.rmtree(_tmp / "creatives", ignore_errors=True)
    Base.metadata.create_all(engine)
    yield
    Base.metadata.drop_all(engine)


@pytest.fixture
def db():
    with SessionLocal() as session:
        yield session


@pytest.fixture
def sample(db):
    from app.services import sample_data

    sample_data.load(db)
    return db
