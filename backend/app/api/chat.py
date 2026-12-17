import json

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified

from ..core.security import require_admin
from ..db import get_db
from ..models import Alert, ChatMessage, ChatSession, utcnow
from ..services import sample_data

router = APIRouter(prefix="/api/chat", tags=["chat"], dependencies=[Depends(require_admin)])


# A deleted report keeps an empty row, so the worker does not write the same report again.
DELETED = "deleted"


class Message(BaseModel):
    text: str = Field(min_length=1, max_length=8000)


def _iso(value):
    return value.isoformat() + "Z"


def _chat(chat: ChatSession) -> dict:
    return {"id": chat.id, "title": chat.title, "kind": chat.kind, "status": chat.status,
            "unread": chat.unread, "updated_at": _iso(chat.updated_at)}


def _get(db: Session, chat_id: int) -> ChatSession:
    chat = db.get(ChatSession, chat_id)
    if chat is None or chat.status == DELETED:
        raise HTTPException(404, "Chat not found.")
    return chat


@router.get("/overview")
def overview(db: Session = Depends(get_db)):
    chats = db.scalars(select(ChatSession).where(ChatSession.status != DELETED)
                       .order_by(ChatSession.updated_at.desc()).limit(100))
    alerts = db.scalars(select(Alert).order_by(Alert.read, Alert.created_at.desc()).limit(20))
    return {
        "chats": [_chat(c) for c in chats],
        "alerts": [{"id": a.id, "title": a.title, "detail": a.detail, "read": a.read,
                    "is_sample": a.is_sample, "created_at": _iso(a.created_at)} for a in alerts],
        "unread": db.scalar(select(func.count()).select_from(ChatSession).where(ChatSession.unread))
        + db.scalar(select(func.count()).select_from(Alert).where(Alert.read.is_(False))),
        "sample_data": sample_data.present(db),
    }


@router.post("/alerts/{alert_id}/read")
def read_alert(alert_id: int, db: Session = Depends(get_db)):
    alert = db.get(Alert, alert_id)
    if alert is None:
        raise HTTPException(404, "Alert not found.")
    alert.read = True
    db.commit()
    return {"ok": True}


@router.post("/sessions", status_code=201)
def create_chat(db: Session = Depends(get_db)):
    chat = ChatSession()
    db.add(chat)
    db.commit()
    return _chat(chat)


def _delete(db: Session, chat: ChatSession) -> None:
    db.execute(delete(ChatMessage).where(ChatMessage.chat_id == chat.id))
    if chat.report_key:
        chat.status, chat.unread, chat.title = DELETED, False, ""
    else:
        db.delete(chat)


@router.delete("/sessions/{chat_id}")
async def delete_chat(chat_id: int, request: Request, db: Session = Depends(get_db)):
    chat = _get(db, chat_id)
    if request.app.state.runner.is_running(chat_id) or chat.status == "running":
        raise HTTPException(409, "Stop the answer, or wait for it to finish, before deleting.")
    _delete(db, chat)
    db.commit()
    return {"ok": True}


@router.delete("/sessions")
async def delete_all(request: Request, db: Session = Depends(get_db)):
    """Delete the whole history, except answers still being written."""
    chats = list(db.scalars(select(ChatSession).where(ChatSession.status.not_in((DELETED, "running")))))
    chats = [c for c in chats if not request.app.state.runner.is_running(c.id)]
    for chat in chats:
        _delete(db, chat)
    db.commit()
    return {"deleted": len(chats)}


@router.get("/sessions/{chat_id}")
def get_chat(chat_id: int, db: Session = Depends(get_db)):
    chat = _get(db, chat_id)
    if chat.unread and chat.status != "running":
        # Keep updated_at unchanged so reading a chat does not reorder the list.
        chat.unread = False
        flag_modified(chat, "updated_at")  # stops the column's onupdate from replacing it
        db.commit()
    messages = db.scalars(select(ChatMessage).where(ChatMessage.chat_id == chat_id).order_by(ChatMessage.id))
    return {**_chat(chat), "messages": [
        {"id": m.id, "role": m.role, "content": m.content, "data": m.data, "created_at": _iso(m.created_at)}
        for m in messages]}


@router.post("/sessions/{chat_id}/messages", status_code=202)
async def send_message(chat_id: int, body: Message, request: Request, db: Session = Depends(get_db)):
    runner = request.app.state.runner
    chat = _get(db, chat_id)
    text = body.text.strip()
    if not text:
        raise HTTPException(422, "Type a message first.")
    if runner.is_running(chat_id) or chat.status == "running":
        raise HTTPException(409, "Wait for the current answer to finish.")
    if chat.title == "New chat":
        chat.title = text[:80]
    chat.status = "running"
    chat.updated_at = utcnow()
    db.add(ChatMessage(chat_id=chat_id, role="user", content=text))
    db.commit()
    # No await since the running check, so two requests cannot both start a turn.
    runner.start(chat_id, text)
    return {"ok": True}


@router.post("/sessions/{chat_id}/stop")
async def stop(chat_id: int, request: Request):
    return {"stopped": await request.app.state.runner.interrupt(chat_id)}


@router.get("/sessions/{chat_id}/stream")
async def stream(chat_id: int, request: Request):
    async def events():
        async for event in request.app.state.runner.subscribe(chat_id):
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
