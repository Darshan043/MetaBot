"""Secret encryption and the single-admin login."""

import hashlib
import hmac
import time

from cryptography.fernet import Fernet, InvalidToken
from fastapi import HTTPException, Request

from .settings import get_settings

COOKIE_NAME = "metabot_session"
SESSION_SECONDS = 12 * 3600


def _secret_key() -> str:
    key = get_settings().secret_key
    if not key:
        raise RuntimeError("SECRET_KEY is not set. Run: python -m scripts.init_env")
    return key


def encrypt(value: str) -> str:
    return Fernet(_secret_key()).encrypt(value.encode()).decode()


def decrypt(value: str) -> str:
    try:
        return Fernet(_secret_key()).decrypt(value.encode()).decode()
    except InvalidToken as exc:
        raise RuntimeError("A saved secret cannot be decrypted. Was SECRET_KEY changed?") from exc


def _sign(payload: str) -> str:
    # The password is part of the MAC key, so changing it signs everyone out.
    key = (_secret_key() + get_settings().admin_password).encode()
    return hmac.new(key, payload.encode(), hashlib.sha256).hexdigest()


def create_session_token(now: float | None = None) -> str:
    expires = str(int((now or time.time()) + SESSION_SECONDS))
    return f"{expires}.{_sign(expires)}"


def verify_session_token(token: str) -> bool:
    expires, _, signature = token.partition(".")
    if not expires.isdigit() or not hmac.compare_digest(signature.encode(), _sign(expires).encode()):
        return False
    return int(expires) > time.time()


def check_password(candidate: str) -> bool:
    expected = get_settings().admin_password
    return bool(expected) and hmac.compare_digest(candidate.encode(), expected.encode())


def require_admin(request: Request) -> None:
    token = request.cookies.get(COOKIE_NAME, "")
    if not token or not verify_session_token(token):
        raise HTTPException(status_code=401, detail="Please sign in.")
