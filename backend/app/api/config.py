import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from ..connectors.meta import MetaClient, MetaError
from ..core.security import require_admin
from ..core.settings import get_settings
from ..db import get_db
from ..models import Ad, AdAccount, AdAsset, Asset
from ..services import analysis, config_store, folders, sample_data, storage, sync

router = APIRouter(prefix="/api/config", tags=["config"], dependencies=[Depends(require_admin)])

MAX_UPLOAD_BYTES = 200 * 1024 * 1024


class SettingsUpdate(BaseModel):
    """Only the fields sent are changed. Blank secrets are ignored."""

    meta_app_id: str | None = Field(None, max_length=50)
    meta_app_secret: str | None = Field(None, max_length=200)
    meta_access_token: str | None = Field(None, max_length=1000)
    conversion_action_types: list[str] | None = Field(None, min_length=1, max_length=20)
    revenue_action_types: list[str] | None = Field(None, max_length=20)
    min_impressions: int | None = Field(None, ge=1, le=10_000_000)
    min_conversions: int | None = Field(None, ge=1, le=100_000)
    fatigue_ctr_drop_pct: int | None = Field(None, ge=1, le=95)
    backfill_days: int | None = Field(None, ge=1, le=sync.MAX_BACKFILL_DAYS)
    sync_enabled: bool | None = None
    sync_hour: int | None = Field(None, ge=0, le=23)
    report_hour: int | None = Field(None, ge=0, le=23)
    report_daily: bool | None = None
    report_weekly: bool | None = None
    report_monthly: bool | None = None
    auto_report: bool | None = None
    whisper_model: str | None = Field(None, pattern=r"^(tiny|base|small|medium|large-v3|large-v3-turbo)$")
    ref_prefix: str | None = None
    openai_api_key: str | None = Field(None, max_length=300)
    openai_model: str | None = Field(None, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")
    twelvelabs_api_key: str | None = Field(None, max_length=300)

    @field_validator("ref_prefix")
    @classmethod
    def safe_prefix(cls, value):
        import re

        if value is not None and not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,15}", value.strip()):
            raise ValueError("Use letters, digits, - or _, starting with a letter.")
        return value


class TestRequest(BaseModel):
    meta_access_token: str = Field("", max_length=1000)
    meta_app_secret: str = Field("", max_length=200)


class Selection(BaseModel):
    selected: bool


class SyncRequest(BaseModel):
    kind: str = "manual"


class NewFolder(BaseModel):
    name: str = Field("", max_length=80)


def _state(db: Session) -> dict:
    return {
        "settings": config_store.public_settings(db),
        "accounts": [{"id": a.id, "name": a.name, "currency": a.currency, "selected": a.selected,
                      "platform": a.platform, "is_sample": a.is_sample}
                     for a in db.scalars(select(AdAccount).order_by(AdAccount.name))],
        "creatives_dir": str(folders.root()),
        "folders": folders.overview(db),
        "sample_data": sample_data.present(db),
        "sync_runs": sync.latest_runs(db),
    }


@router.get("")
def get_config(db: Session = Depends(get_db)):
    return _state(db)


@router.put("")
def update_config(body: SettingsUpdate, db: Session = Depends(get_db)):
    changes = body.model_dump(exclude_unset=True, exclude_none=True)
    for key, value in changes.items():
        if isinstance(value, str):
            value = value.strip()
            # A blank or masked secret means "keep the saved one".
            if key in config_store.SECRET_KEYS and (not value or value.startswith("•")):
                continue
        if isinstance(value, list):
            value = [v.strip() for v in value if v.strip()]
        config_store.put(db, key, value)
    db.commit()
    return _state(db)


@router.post("/meta/test")
def test_meta(body: TestRequest, db: Session = Depends(get_db)):
    """Check a token (typed, or the saved one) and import the ad accounts it can read."""
    token = body.meta_access_token.strip()
    secret = body.meta_app_secret.strip()
    name = None
    try:
        if token:
            client = MetaClient(token, secret, get_settings().meta_graph_version)
        else:
            client = sync.make_client(db)
        with client:
            me = client.me()
            name = me.get("name", me.get("id"))
            permissions = client.permissions()
            accounts = client.ad_accounts()
    except MetaError as exc:
        # `name` is set when the token itself works but lacks access.
        return {"ok": False, "error": str(exc), "user": name}

    warnings = []
    if "ads_read" not in permissions and "ads_management" not in permissions:
        warnings.append("The token does not have ads_read, so performance data cannot be read.")
    if not accounts:
        warnings.append("No ad accounts are assigned to this token. A Page token cannot read ads.")
    elif not token:
        # Import only for the saved token, so a trial token cannot change stored accounts.
        sample_data.remove(db)
        sync.import_accounts(db, accounts)
    return {"ok": not warnings, "user": name, "permissions": permissions,
            "accounts": [{"id": a["id"], "name": a.get("name", a["id"])} for a in accounts],
            "warnings": warnings}


@router.put("/accounts/{account_id}")
def select_account(account_id: str, body: Selection, db: Session = Depends(get_db)):
    account = db.get(AdAccount, account_id)
    if account is None:
        raise HTTPException(404, "Account not found.")
    account.selected = body.selected
    db.commit()
    return _state(db)


@router.post("/sync", status_code=202)
def start_sync(body: SyncRequest, db: Session = Depends(get_db)):
    if body.kind not in ("manual", "backfill"):
        raise HTTPException(422, "Unknown sync type.")
    if not config_store.get(db, "meta_access_token"):
        raise HTTPException(400, "Add a Meta access token first.")
    try:
        run = sync.start_in_background(db, body.kind)
    except sync.SyncBusy as exc:
        raise HTTPException(409, str(exc)) from None
    return {"run_id": run.id}


@router.post("/folders", status_code=201)
def new_folder(body: NewFolder | None = None, db: Session = Depends(get_db)):
    try:
        folder = folders.create_next(db, body.name if body and body.name.strip() else None)
    except folders.FolderError as exc:
        raise HTTPException(422, str(exc)) from None
    except OSError as exc:
        raise HTTPException(500, f"Could not create the folder: {exc.strerror}") from None
    return {"code": folder.code, "name": folder.name, "path": str(folders.root() / folder.folder), **_state(db)}


@router.post("/folders/{code}/files")
def upload_folder_files(code: str, files: list[UploadFile] = File(...), db: Session = Depends(get_db)):
    """Add several creatives to one folder. The folder code is unchanged."""
    try:
        result = folders.store_uploads(db, code, [(item.filename or "", item.file) for item in files])
    except folders.FolderError as exc:
        status = 404 if str(exc) == "No folder with that code." else 422
        raise HTTPException(status, str(exc)) from None
    return {**result, **_state(db)}


@router.post("/folders/scan")
def scan_folders(db: Session = Depends(get_db)):
    result = folders.scan(db)
    return {"result": result, **_state(db)}


@router.post("/assets/{asset_id}/analyse")
def analyse_asset(asset_id: int, db: Session = Depends(get_db)):
    asset = db.get(Asset, asset_id)
    if asset is None or not asset.file_path:
        raise HTTPException(404, "No file for this creative.")
    if asset.source == "sample":
        raise HTTPException(409, "Sample creatives are not analysed.")
    try:
        analysis.request(db, asset)
    except analysis.AnalysisError as exc:
        raise HTTPException(409, str(exc)) from None
    return _state(db)


@router.post("/sample-data")
def load_sample(db: Session = Depends(get_db)):
    try:
        sample_data.load(db)
    except sample_data.RealDataPresent as exc:
        raise HTTPException(409, str(exc)) from None
    return _state(db)


@router.delete("/sample-data")
def remove_sample(db: Session = Depends(get_db)):
    sample_data.remove(db)
    folders.link(db)
    return _state(db)


@router.post("/creatives/upload")
def upload_creative(ad_id: str = Form(..., max_length=64), file: UploadFile = File(...),
                    db: Session = Depends(get_db)):
    """Attach one file to one ad, when a creative folder is not suitable."""
    ad = db.get(Ad, ad_id.strip())
    if ad is None:
        raise HTTPException(404, "No ad with that ID. Sync first, then upload.")
    suffix = ("." + file.filename.rsplit(".", 1)[-1].lower()) if file.filename and "." in file.filename else ""
    if suffix in storage.IMAGE_EXTENSIONS:
        kind = "image"
    elif suffix in storage.VIDEO_EXTENSIONS:
        kind = "video"
    else:
        raise HTTPException(415, "Upload a JPG, PNG, GIF, WEBP, MP4 or MOV file.")
    head = file.file.read(16)
    signatures = {
        ".jpg": head.startswith(b"\xff\xd8\xff"), ".jpeg": head.startswith(b"\xff\xd8\xff"),
        ".png": head.startswith(b"\x89PNG"), ".gif": head.startswith(b"GIF8"),
        ".webp": head[:4] == b"RIFF" and head[8:12] == b"WEBP",
        ".mp4": head[4:8] == b"ftyp", ".mov": head[4:8] in (b"ftyp", b"moov", b"wide", b"mdat"),
    }
    if not signatures[suffix]:
        raise HTTPException(415, "The file content does not match its extension.")
    file.file.seek(0)

    account = db.get(AdAccount, ad.account_id)
    platform = account.platform if account else "meta"
    external_id = f"upload-{uuid.uuid4().hex}"
    path = storage.stem_for(platform, external_id).with_suffix(suffix)
    path.parent.mkdir(parents=True, exist_ok=True)
    size = 0
    with path.open("wb") as handle:
        while chunk := file.file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                handle.close()
                path.unlink()
                raise HTTPException(413, "The file is larger than 200 MB.")
            handle.write(chunk)

    previous = db.scalar(select(Asset).join(AdAsset, AdAsset.asset_id == Asset.id)
                         .where(AdAsset.ad_id == ad.id).limit(1))
    asset = Asset(platform=platform, external_id=external_id, kind=kind, source="upload",
                  file_path=storage.relative(path), analysis_status="pending",
                  headline=previous.headline if previous else "", body=previous.body if previous else "",
                  cta=previous.cta if previous else "")
    db.add(asset)
    db.flush()
    db.execute(delete(AdAsset).where(AdAsset.ad_id == ad.id))
    db.add(AdAsset(ad_id=ad.id, asset_id=asset.id))
    db.commit()
    return {"asset_id": asset.id, "ad": ad.name, "kind": kind}
