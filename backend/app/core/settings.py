from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]
ROOT_DIR = BACKEND_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT_DIR / ".env", extra="ignore")

    database_url: str = "sqlite:///./metabot.db"
    admin_password: str = ""
    secret_key: str = ""
    storage_dir: Path = ROOT_DIR / "storage"

    creatives_dir: Path = ROOT_DIR / "creatives"
    models_dir: Path = ROOT_DIR / "models"

    meta_app_id: str = ""
    meta_app_secret: str = ""
    meta_access_token: str = ""
    meta_ad_account_id: str = ""
    meta_graph_version: str = "v26.0"

    # Never logged or returned to the browser. A value saved in settings wins over this.
    openai_api_key: str = ""
    openai_model: str = "gpt-4.1-mini"
    groq_api_key: str = ""
    groq_model: str = "qwen/qwen3.8-27b"
    twelvelabs_api_key: str = ""

    # Legacy compatibility for archived Gemini code. Not exposed by active settings/routes.
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.6-flash"

    @property
    def resolved_database_url(self) -> str:
        """Anchor relative SQLite paths to backend/ so API and worker share one file."""
        prefix = "sqlite:///./"
        if self.database_url.startswith(prefix):
            return f"sqlite:///{(BACKEND_DIR / self.database_url[len(prefix):]).as_posix()}"
        return self.database_url


@lru_cache
def get_settings() -> Settings:
    return Settings()
