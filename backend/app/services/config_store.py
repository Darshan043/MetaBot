"""Settings editable on the Config page. Secrets are stored encrypted."""

import json
from typing import Any

from sqlalchemy import event, select
from sqlalchemy.orm import Session

from ..core import security
from ..core.settings import get_settings
from ..models import Setting

SECRET_KEYS = {
    "meta_app_secret", "meta_access_token", "openai_api_key", "groq_api_key",
    # Read compatibility for previously encrypted rows. These keys are no longer
    # configurable or exposed by the active provider settings.
    "gemini_api_key", "twelvelabs_api_key",
}
ENV_FALLBACKS = (
    "meta_app_id", "meta_app_secret", "meta_access_token", "openai_api_key", "groq_api_key",
    "twelvelabs_api_key",
)
# Provider keys are encrypted like the Meta secrets, and are omitted from API responses entirely.
HIDDEN_SECRETS = {"openai_api_key", "groq_api_key", "twelvelabs_api_key"}

DEFAULTS: dict[str, Any] = {
    "meta_app_id": "",
    "meta_app_secret": "",
    "meta_access_token": "",
    "conversion_action_types": ["lead"],
    "revenue_action_types": ["omni_purchase"],
    "min_impressions": 1000,
    "min_conversions": 10,
    "fatigue_ctr_drop_pct": 20,
    "backfill_days": 90,
    "sync_enabled": True,
    "sync_hour": 6,
    "report_hour": 8,
    "report_daily": False,
    "report_weekly": False,
    "report_monthly": False,
    "whisper_model": "small",
    "ref_prefix": "FZ-",
    "auto_report": True,
    "openai_api_key": "",
    "openai_model": "gpt-4.1-mini",
    "groq_api_key": "",
    "groq_model": "qwen/qwen3.8-27b",
    "twelvelabs_api_key": "",
}
# Retained only for archived Gemini modules and their offline history tests. These are
# excluded from the active settings schema and public settings response.
LEGACY_DEFAULTS: dict[str, Any] = {
    "gemini_api_key": "",
    "gemini_model": "gemini-3.6-flash",
}


CACHE = "settings_cache"


@event.listens_for(Session, "after_transaction_end")
def _forget(session: Session, _transaction) -> None:
    session.info.pop(CACHE, None)


def _stored(db: Session) -> dict[str, str]:
    """All rows in one query, kept for the current transaction: rankings read settings often."""
    if CACHE not in db.info:
        db.info[CACHE] = dict(db.execute(select(Setting.key, Setting.value)).all())
    return db.info[CACHE]


def get(db: Session, key: str) -> Any:
    stored = _stored(db).get(key)
    if stored is None:
        if key in ENV_FALLBACKS:
            return getattr(get_settings(), key)
        if key == "openai_model":
            return get_settings().openai_model or DEFAULTS["openai_model"]
        if key == "groq_model":
            return get_settings().groq_model or DEFAULTS["groq_model"]
        return LEGACY_DEFAULTS.get(key, DEFAULTS.get(key, ""))
    raw = security.decrypt(stored) if key in SECRET_KEYS else stored
    return json.loads(raw)


def put(db: Session, key: str, value: Any) -> None:
    if key not in DEFAULTS and key not in LEGACY_DEFAULTS:
        raise KeyError(key)
    raw = json.dumps(value)
    if key in SECRET_KEYS:
        raw = security.encrypt(raw)
    row = db.get(Setting, key)
    if row is None:
        db.add(Setting(key=key, value=raw))
    else:
        row.value = raw
    db.flush()
    db.info.pop(CACHE, None)


def mask(value: str) -> str:
    if not value:
        return ""
    return "••••" + value[-4:] if len(value) > 8 else "••••"


def public_settings(db: Session) -> dict[str, Any]:
    """Everything the browser may see. Meta secrets are masked. Provider keys are left out."""
    result = {}
    for key in DEFAULTS:
        if key in HIDDEN_SECRETS:
            continue
        value = get(db, key)
        result[key] = mask(value) if key in SECRET_KEYS else value
    result["openai_configured"] = bool(str(get(db, "openai_api_key") or "").strip())
    result["groq_configured"] = bool(str(get(db, "groq_api_key") or "").strip())
    result["twelvelabs_configured"] = bool(str(get(db, "twelvelabs_api_key") or "").strip())
    return result
