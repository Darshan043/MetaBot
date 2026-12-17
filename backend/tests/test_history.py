from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.models import ChatMessage, ChatSession
from app.services import reports


@pytest.fixture
def signed_in():
    with TestClient(app) as client:
        assert client.post("/api/auth/login", json={"password": "test-password"}).status_code == 200
        yield client


def test_delete_one_chat_and_all(signed_in, db):
    first = signed_in.post("/api/chat/sessions").json()["id"]
    signed_in.post("/api/chat/sessions")
    busy = ChatSession(status="running")
    db.add(busy)
    db.commit()

    assert signed_in.delete(f"/api/chat/sessions/{busy.id}").status_code == 409
    assert signed_in.delete(f"/api/chat/sessions/{first}").status_code == 200
    assert signed_in.get(f"/api/chat/sessions/{first}").status_code == 404
    assert signed_in.delete("/api/chat/sessions").json() == {"deleted": 1}
    assert [c["id"] for c in signed_in.get("/api/chat/overview").json()["chats"]] == [busy.id]


def test_deleted_report_is_hidden_and_not_rewritten(signed_in, db):
    signed_in.post("/api/config/sample-data")
    signed_in.put("/api/config", json={"report_weekly": True, "report_hour": 0})
    now = datetime.now().replace(hour=23)
    item = reports.due(db, now)[0]
    chat_id = reports.create(db, item)
    db.get(ChatSession, chat_id).status = "idle"
    db.commit()

    assert signed_in.delete(f"/api/chat/sessions/{chat_id}").status_code == 200
    db.expire_all()
    assert item.key not in [d.key for d in reports.due(db, now)]
    assert signed_in.get(f"/api/chat/sessions/{chat_id}").status_code == 404
    assert db.query(ChatMessage).filter_by(chat_id=chat_id).count() == 0
    assert chat_id not in [c["id"] for c in signed_in.get("/api/chat/overview").json()["chats"]]
