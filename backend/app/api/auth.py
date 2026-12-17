import time

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field

from ..core import security

router = APIRouter(prefix="/api/auth", tags=["auth"])

WINDOW_SECONDS, MAX_FAILURES = 300, 10
_failures: dict[str, list[float]] = {}


class Login(BaseModel):
    password: str = Field(max_length=500)


@router.post("/login")
def login(body: Login, request: Request, response: Response):
    client = request.client.host if request.client else "unknown"
    now = time.time()
    recent = [t for t in _failures.get(client, []) if now - t < WINDOW_SECONDS]
    if len(recent) >= MAX_FAILURES:
        raise HTTPException(429, "Too many attempts. Wait a few minutes.")
    if not security.check_password(body.password):
        _failures[client] = [*recent, now]
        raise HTTPException(401, "Wrong password.")
    _failures.pop(client, None)
    response.set_cookie(
        security.COOKIE_NAME, security.create_session_token(), max_age=security.SESSION_SECONDS,
        httponly=True, samesite="strict", secure=request.url.scheme == "https",
    )
    return {"ok": True}


@router.post("/logout")
def logout(response: Response):
    response.delete_cookie(security.COOKIE_NAME)
    return {"ok": True}


@router.get("/me", dependencies=[Depends(security.require_admin)])
def me():
    return {"ok": True}
