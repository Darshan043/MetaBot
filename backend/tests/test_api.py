from datetime import datetime

import pytest
from fastapi.testclient import TestClient

from app.core import security
from app.main import app
from app.models import Setting
from app.services import reports


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def signed_in(client):
    assert client.post("/api/auth/login", json={"password": "test-password"}).status_code == 200
    return client


@pytest.mark.parametrize("path", [
    "/api/dashboard", "/api/config", "/api/chat/overview", "/api/assets/1/file",
    "/api/chat/sessions/1/stream",
])
def test_everything_needs_login(client, path):
    assert client.get(path).status_code == 401


def test_wrong_password_and_forged_cookie(client):
    assert client.post("/api/auth/login", json={"password": "no"}).status_code == 401
    client.cookies.set(security.COOKIE_NAME, "9999999999.forged")
    assert client.get("/api/auth/me").status_code == 401


def test_secrets_are_encrypted_and_never_returned(signed_in, db):
    token = "EAAB-very-secret-token-1234"
    response = signed_in.put("/api/config", json={"meta_access_token": token, "min_impressions": 500})
    assert response.status_code == 200 and token not in response.text
    assert response.json()["settings"]["meta_access_token"].endswith("1234")
    assert token not in db.get(Setting, "meta_access_token").value
    # Sending the mask or a blank back must keep the saved secret.
    signed_in.put("/api/config", json={"meta_access_token": "••••1234", "meta_app_secret": ""})
    assert signed_in.get("/api/config").json()["settings"]["meta_access_token"].endswith("1234")


def test_invalid_settings_rejected(signed_in):
    assert signed_in.put("/api/config", json={"sync_hour": 40}).status_code == 422


def test_dashboard_empty_then_with_sample(signed_in):
    empty = signed_in.get("/api/dashboard").json()
    assert empty["totals"] is None and empty["creatives"] == []

    assert signed_in.post("/api/config/sample-data").status_code == 200
    data = signed_in.get("/api/dashboard").json()
    assert data["sample_data"] and data["totals"]["spend"] > 0 and len(data["trend"]) == 30
    assert {g["key"] for g in data["by_format"]} == {"image", "video"}
    posted = data["posted"]
    assert posted and all(ad["files"] for ad in posted)
    assert [ad["spend"] for ad in posted] == sorted((ad["spend"] for ad in posted), reverse=True)
    assert round(sum(ad["spend"] for ad in posted), 1) == round(data["totals"]["spend"], 1)
    asset_id = data["creatives"][0]["asset_id"]
    image = signed_in.get(f"/api/assets/{asset_id}/file")
    assert image.status_code == 200 and "sandbox" in image.headers["content-security-policy"]

    assert signed_in.delete("/api/config/sample-data").status_code == 200
    assert signed_in.get("/api/dashboard").json()["totals"] is None


def test_upload_checks_type_and_links_to_ad(signed_in):
    signed_in.post("/api/config/sample-data")

    def upload(name, content, ad_id="sample_ad_s1_0"):
        return signed_in.post("/api/config/creatives/upload", data={"ad_id": ad_id},
                              files={"file": (name, content)})

    assert upload("x.svg", b"<svg/>").status_code == 415
    assert upload("x.png", b"<html>not a png").status_code == 415
    assert upload("x.png", b"\x89PNG\r\n", ad_id="missing").status_code == 404
    response = upload("../../x.png", b"\x89PNG\r\n\x1a\n")
    assert response.status_code == 200 and response.json()["kind"] == "image"
    # Sample removal also works after an upload replaced a link.
    assert signed_in.delete("/api/config/sample-data").status_code == 200


def test_chat_flow(signed_in):
    signed_in.post("/api/config/sample-data")
    chat = signed_in.post("/api/chat/sessions").json()
    path = f"/api/chat/sessions/{chat['id']}"
    assert signed_in.post(f"{path}/messages", json={"text": "  "}).status_code == 422
    assert signed_in.post(f"{path}/messages", json={"text": "compare campaigns"}).status_code == 202
    assert '"done"' in signed_in.get(f"{path}/stream").text
    result = signed_in.get(path).json()
    assert result["title"] == "compare campaigns" and result["status"] == "idle"
    assert "Campaigns compared" in result["messages"][-1]["content"]
    # Reading clears the unread flag without changing when the chat was last active.
    again = signed_in.get(path).json()
    assert again["unread"] is False and again["updated_at"] == result["updated_at"]


def test_report_periods_and_due(sample):
    today = datetime(2026, 3, 4).date()  # a Wednesday
    assert [d.isoformat() for d in reports.period_for("weekly", today)] == ["2026-02-23", "2026-03-01"]
    assert [d.isoformat() for d in reports.period_for("monthly", today)] == ["2026-02-01", "2026-02-28"]
    from app.services import config_store

    config_store.put(sample, "report_daily", True)
    sample.commit()
    now = datetime.now().replace(hour=23)
    [item] = reports.due(sample, now)
    assert item.command == "daily report"
    reports.create(sample, item)
    assert reports.due(sample, now) == []


def test_bad_prefix_rejected(signed_in):
    assert signed_in.put("/api/config", json={"ref_prefix": "../x"}).status_code == 422


def test_creative_folder_endpoints(signed_in):
    created = signed_in.post("/api/config/folders")
    assert created.status_code == 201 and created.json()["code"] == "FZ-0001"
    scanned = signed_in.post("/api/config/folders/scan").json()
    assert scanned["folders"][0]["status"] == "empty"
    assert signed_in.get("/api/dashboard").json()["folders"][0]["code"] == "FZ-0001"
    assert signed_in.get("/api/assets/99/analysis").status_code == 404
    assert signed_in.post("/api/config/assets/99/analyse").status_code == 404
