"""Custom folder names and multi-file uploads. The folder code stays the Meta match key."""

from datetime import date, timedelta
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import func, select

from app.main import app
from app.models import Ad, AdAccount, AdAsset, Asset, CreativeFolder, DailyInsight
from app.services import folders, storage

YESTERDAY = date.today() - timedelta(days=1)
MP4 = b"\x00\x00\x00\x18ftypisom\x00\x00\x00\x00" + b"\x00" * 16
MOV = b"\x00\x00\x00\x10mdat" + b"\x00" * 24


def image(fmt: str, colour: str) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (8, 8), colour).save(buffer, format=fmt)
    return buffer.getvalue()


def upload(db, code: str, files: list[tuple[str, bytes]]):
    return folders.store_uploads(db, code, [(name, BytesIO(data)) for name, data in files])


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def signed_in(client):
    assert client.post("/api/auth/login", json={"password": "test-password"}).status_code == 200
    return client


def test_custom_name_gets_the_next_code_and_leaves_matching_on_the_code(db):
    folder = folders.create_next(db, "  Summer   launch  ")
    assert folder.code == "FZ-0001" and folder.name == "Summer launch"
    assert folder.folder == "FZ-0001"
    assert (folders.root() / "FZ-0001" / "notes.txt").is_file()
    assert not (folders.root() / "Summer launch").exists()
    second = folders.create_next(db)
    assert second.code == "FZ-0002" and second.name == "FZ-0002"

    db.add(AdAccount(id="act_1", platform="meta", name="Real", currency="INR", selected=True))
    db.flush()
    for ad_id, name in (("ad-named", "Summer launch"), ("ad-coded", "Prospecting FZ-0001")):
        db.add(Ad(id=ad_id, account_id="act_1", campaign_id="c", adset_id="s", name=name, status="ACTIVE"))
        db.flush()
        db.add(DailyInsight(ad_id=ad_id, day=YESTERDAY, spend=10, impressions=2000, clicks=20, actions={"lead": 5}))
    db.commit()
    png, jpeg = image("PNG", "red"), image("JPEG", "blue")
    result = upload(db, "FZ-0001", [("one.png", png), ("two.jpg", jpeg)])
    assert [item["kind"] for item in result["added"]] == ["image", "image"]
    assets = db.scalars(select(Asset).where(Asset.ref_code == "FZ-0001")).all()
    assert len(assets) == 2
    assert {asset.kind for asset in assets} == {"image"}
    assert all(asset.source == "folder" and storage.resolve(asset.file_path) for asset in assets)
    linked = set(db.scalars(select(AdAsset.ad_id)))
    assert linked == {"ad-coded"}
    assert db.get(CreativeFolder, "FZ-0001").name == "Summer launch"


def test_multiple_videos_are_stored_under_the_folder_code(db):
    folder = folders.create_next(db, "Product film")
    result = upload(db, folder.code, [("intro.mp4", MP4), ("cut.mov", MOV)])
    assert [item["kind"] for item in result["added"]] == ["video", "video"]
    kinds = db.scalars(select(Asset.kind).where(Asset.ref_code == folder.code)).all()
    assert kinds == ["video", "video"]


def test_invalid_and_oversized_files_are_rejected(db, monkeypatch):
    folder = folders.create_next(db, "Checked")
    with pytest.raises(folders.FolderError):
        upload(db, folder.code, [("notes.svg", b"<svg/>"), ("bad.png", b"not a png")])
    assert db.scalar(select(func.count()).select_from(Asset)) == 0

    monkeypatch.setattr(folders, "MAX_UPLOAD_BYTES", 8)
    with pytest.raises(folders.FolderError, match="larger than"):
        upload(db, folder.code, [("big.png", image("PNG", "green"))])
    assert db.scalar(select(func.count()).select_from(Asset)) == 0
    monkeypatch.setattr(folders, "MAX_UPLOAD_BYTES", 200 * 1024 * 1024)

    mixed = upload(db, folder.code, [("ok.png", image("PNG", "white")), ("nope.txt", b"hello")])
    assert len(mixed["added"]) == 1 and mixed["rejected"][0]["name"] == "nope.txt"
    assert db.scalar(select(func.count()).select_from(Asset)) == 1


def test_duplicate_bytes_are_not_imported_twice(db):
    folder = folders.create_next(db, "Duplicates")
    png = image("PNG", "red")
    first = upload(db, folder.code, [("one.png", png), ("same.png", png)])
    assert len(first["added"]) == 1 and len(first["duplicates"]) == 1
    second = upload(db, folder.code, [("again.png", png)])
    assert second["added"] == [] and len(second["duplicates"]) == 1
    assert db.scalar(select(func.count()).select_from(Asset)) == 1
    folders.scan(db)
    assert db.scalar(select(func.count()).select_from(Asset)) == 1


def test_a_folder_without_a_display_name_still_uses_its_code(db):
    db.add(CreativeFolder(code="FZ-0004", folder="FZ-0004", status="empty"))
    db.commit()
    path = folders.root() / "FZ-0004"
    path.mkdir(parents=True)
    Image.new("RGB", (8, 8), "red").save(path / "ad.png")
    # The file was just written, so move its clock back the way a finished copy would look.
    import os
    import time
    settled = time.time() - (folders.SETTLE_SECONDS + 2)
    os.utime(path / "ad.png", (settled, settled))
    folders.scan(db)
    folder = db.get(CreativeFolder, "FZ-0004")
    assert folder.name == "FZ-0004" and folder.code == "FZ-0004" and folder.status == "ready"
    assert db.scalars(select(Asset.ref_code)).one() == "FZ-0004"
    listed = folders.overview(db)[0]
    assert listed["name"] == "FZ-0004" and listed["code"] == "FZ-0004" and len(listed["files"]) == 1


def test_folder_endpoints_accept_a_name_and_several_files(signed_in):
    created = signed_in.post("/api/config/folders", json={"name": "Launch film"})
    assert created.status_code == 201
    body = created.json()
    assert body["code"] == "FZ-0001" and body["name"] == "Launch film"
    assert body["folders"][0]["name"] == "Launch film"
    assert signed_in.post("/api/config/folders", json={"name": "bad/name"}).status_code == 422

    uploaded = signed_in.post(
        "/api/config/folders/FZ-0001/files",
        files=[
            ("files", ("one.png", image("PNG", "red"), "image/png")),
            ("files", ("two.jpg", image("JPEG", "blue"), "image/jpeg")),
            ("files", ("clip.mp4", MP4, "video/mp4")),
        ],
    )
    assert uploaded.status_code == 200
    saved = uploaded.json()
    assert len(saved["added"]) == 3 and saved["folders"][0]["code"] == "FZ-0001"
    assert {item["kind"] for item in saved["added"]} == {"image", "video"}
    assert signed_in.post("/api/config/folders/FZ-0099/files",
                          files=[("files", ("one.png", image("PNG", "red"), "image/png"))]).status_code == 404
