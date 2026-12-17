"""Creative folders: one per ref code. The code goes into the Meta ad name."""

import hashlib
import os
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import BinaryIO

from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..core.settings import get_settings
from ..models import Ad, AdAccount, AdAsset, AnalysisStage, Asset, CreativeAnalysis, CreativeFolder
from . import config_store, storage

SETTLE_SECONDS = 30  # wait for a copy into the folder to finish
MAX_FILE_BYTES = 500 * 1024 * 1024
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
MAX_UPLOAD_FILES = 20
NOTES_FILE = "notes.txt"
NOTES_TEMPLATE = (
    "# Optional notes for the analysis. Lines starting with # are ignored.\n"
    "# Copy / headline:\n# Audience:\n# Goal:\n"
)


class FolderError(RuntimeError):
    pass


def root() -> Path:
    return get_settings().creatives_dir.resolve()


def is_code(name: str, prefix: str) -> bool:
    """A ref code (prefix then digits) or a numeric Meta ad ID."""
    return bool(re.fullmatch(rf"{re.escape(prefix)}\d+", name, re.IGNORECASE)
                or re.fullmatch(r"\d{10,25}", name))


def matches(code: str, ad_id: str, ad_name: str) -> bool:
    """The whole code must appear: FZ-004 does not match FZ-0042."""
    return ad_id == code or bool(re.search(
        rf"(?<![A-Za-z0-9]){re.escape(code)}(?![A-Za-z0-9])", ad_name, re.IGNORECASE))


def clean_name(name: str) -> str:
    """A display label. It is never used as a directory or as the Meta matching code."""
    cleaned = " ".join(name.split())
    if not cleaned:
        raise FolderError("Enter a folder name.")
    if len(cleaned) > 80:
        raise FolderError("Use a folder name of 80 characters or fewer.")
    if re.search(r"[\x00-\x1f\\/]", cleaned):
        raise FolderError("The folder name cannot include a path or a line break.")
    return cleaned


def create_next(db: Session, name: str | None = None) -> CreativeFolder:
    display = clean_name(name) if name is not None and name.strip() else None
    prefix = config_store.get(db, "ref_prefix")
    pattern = re.compile(rf"{re.escape(prefix)}(\d+)", re.IGNORECASE)
    names = [p.name for p in root().iterdir()] if root().is_dir() else []
    names += list(db.scalars(select(CreativeFolder.code)))
    # Also skip codes already used in ad names, even if their folder is gone.
    names += list(db.scalars(select(Ad.name).where(Ad.name.ilike(f"%{prefix}%"))))
    used = [int(number) for name in names for number in pattern.findall(name)]
    code = f"{prefix}{max(used, default=0) + 1:04d}"
    path = root() / code
    path.mkdir(parents=True, exist_ok=False)
    (path / NOTES_FILE).write_text(NOTES_TEMPLATE, encoding="utf-8")
    folder = CreativeFolder(code=code, folder=code, name=display or code)
    db.add(folder)
    db.commit()
    return folder


def _suffix(filename: str) -> str:
    return Path(filename or "").suffix.lower()


def _kind(filename: str, head: bytes) -> str:
    """Image or video when the extension and the first bytes agree."""
    suffix = _suffix(filename)
    signatures = {
        ".jpg": head.startswith(b"\xff\xd8\xff"), ".jpeg": head.startswith(b"\xff\xd8\xff"),
        ".png": head.startswith(b"\x89PNG"), ".gif": head.startswith(b"GIF8"),
        ".webp": len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP",
        ".mp4": len(head) >= 8 and head[4:8] == b"ftyp",
        ".mov": len(head) >= 8 and head[4:8] in (b"ftyp", b"moov", b"wide", b"mdat"),
    }
    if suffix not in signatures:
        raise FolderError("Upload a JPG, PNG, GIF, WEBP, MP4 or MOV file.")
    if not signatures[suffix]:
        raise FolderError("The file content does not match its extension.")
    return "video" if suffix in storage.VIDEO_EXTENSIONS else "image"


def _safe_stem(filename: str) -> str:
    stem = Path(filename or "").stem
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip(".-")[:40]
    return stem or "file"


def _spool(stream: BinaryIO, dest: Path) -> tuple[int, str, bytes]:
    """Write an upload to a temporary file. The caller deletes it when it is not kept."""
    hasher = hashlib.sha256()
    head = b""
    size = 0
    with dest.open("wb") as handle:
        while chunk := stream.read(1024 * 1024):
            if not isinstance(chunk, bytes):
                chunk = bytes(chunk)
            if len(head) < 16:
                head += chunk[:16 - len(head)]
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                raise FolderError("The file is larger than 200 MB.")
            hasher.update(chunk)
            handle.write(chunk)
    if size == 0:
        raise FolderError("The file is empty.")
    return size, hasher.hexdigest(), head


def store_uploads(db: Session, code: str, files: list[tuple[str, BinaryIO]]) -> dict:
    """Save files into a folder directory, then import them with the scan's content hash."""
    if not files:
        raise FolderError("Choose at least one file.")
    if len(files) > MAX_UPLOAD_FILES:
        raise FolderError(f"Upload up to {MAX_UPLOAD_FILES} files at a time.")
    folder = db.get(CreativeFolder, code)
    if folder is None:
        raise FolderError("No folder with that code.")
    directory = root() / folder.folder
    if not directory.is_dir() or directory.is_symlink():
        raise FolderError("The folder directory is missing.")

    known = set(db.scalars(select(Asset.external_id).where(
        Asset.source == "folder", Asset.ref_code == folder.code)))
    added, duplicates, rejected = [], [], []
    seen: set[str] = set()
    for filename, stream in files:
        label = Path(filename or "").name or "file"
        temporary = directory / f".uploading-{uuid.uuid4().hex}.part"
        try:
            _size, digest, head = _spool(stream, temporary)
            kind = _kind(label, head)
            external_id = f"folder:{folder.code}:{digest[:24]}"
            if external_id in known or external_id in seen:
                duplicates.append({"name": label, "kind": kind})
                temporary.unlink(missing_ok=True)
                continue
            target = directory / f"{_safe_stem(label)}-{digest[:8]}{_suffix(label)}"
            temporary.replace(target)
            settled = time.time() - (SETTLE_SECONDS + 2)
            os.utime(target, (settled, settled))
            seen.add(external_id)
            added.append({"name": label, "kind": kind, "external_id": external_id})
        except FolderError as exc:
            temporary.unlink(missing_ok=True)
            rejected.append({"name": label, "error": str(exc)})
        except OSError as exc:
            temporary.unlink(missing_ok=True)
            rejected.append({"name": label, "error": exc.strerror or "The file could not be saved."})

    if added:
        scan(db)
        found = {external_id: asset_id for external_id, asset_id in db.execute(
            select(Asset.external_id, Asset.id).where(Asset.external_id.in_([item["external_id"] for item in added])))}
        for item in added:
            item["asset_id"] = found.get(item.pop("external_id"))
    if not added and not duplicates and rejected:
        raise FolderError(rejected[0]["error"])
    return {"added": added, "duplicates": duplicates, "rejected": rejected}


def _media_files(path: Path) -> list[Path]:
    wanted = storage.IMAGE_EXTENSIONS | storage.VIDEO_EXTENSIONS
    files = [p for p in path.iterdir()
             if p.suffix.lower() in wanted and p.is_file() and not p.is_symlink()]
    # Videos first: the first file represents the creative in comparisons.
    return sorted(files, key=lambda p: (p.suffix.lower() not in storage.VIDEO_EXTENSIONS, p.name.lower()))


def _read_notes(path: Path) -> str:
    file = path / NOTES_FILE
    if not file.is_file() or file.is_symlink():
        return ""
    text = file.read_text(encoding="utf-8", errors="replace")[:5000]
    return "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#")).strip()


def _digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            sha.update(chunk)
    return sha.hexdigest()


def _delete_assets(db: Session, asset_ids: list[int]) -> None:
    if not asset_ids:
        return
    files = list(db.scalars(select(Asset.file_path).where(Asset.id.in_(asset_ids))))
    db.execute(delete(AdAsset).where(AdAsset.asset_id.in_(asset_ids)))
    db.execute(delete(CreativeAnalysis).where(CreativeAnalysis.asset_id.in_(asset_ids)))
    db.execute(delete(Asset).where(Asset.id.in_(asset_ids)))
    for file in filter(None, (storage.resolve(f) for f in files)):
        file.unlink(missing_ok=True)


def _import(db: Session, folder: CreativeFolder, files: list[Path]) -> None:
    """Copy new or changed files into storage and queue them for analysis."""
    existing = {a.external_id: a for a in db.scalars(
        select(Asset).where(Asset.source == "folder", Asset.ref_code == folder.code))}
    keep = set()
    for file in files:
        digest = _digest(file)
        external_id = f"folder:{folder.code}:{digest[:24]}"
        keep.add(external_id)
        if external_id in existing:
            continue
        kind = "video" if file.suffix.lower() in storage.VIDEO_EXTENSIONS else "image"
        target = storage.stem_for("folders", f"{folder.code}_{digest[:24]}").with_suffix(file.suffix.lower())
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, target)
        db.add(Asset(platform="meta", external_id=external_id, kind=kind, source="folder",
                     ref_code=folder.code, analysis_status="pending",
                     file_path=storage.relative(target), headline=folder.code))
    _delete_assets(db, [a.id for key, a in existing.items() if key not in keep])


def scan(db: Session, now: float | None = None) -> dict:
    """Read the creatives folder, import changes, then link folders to ads."""
    now = now or time.time()
    prefix = config_store.get(db, "ref_prefix")
    base = root()
    base.mkdir(parents=True, exist_ok=True)
    known = {f.code: f for f in db.scalars(select(CreativeFolder))}
    seen, ignored = set(), []

    for path in sorted(p for p in base.iterdir() if p.is_dir() and not p.is_symlink()):
        if not is_code(path.name, prefix):
            ignored.append(path.name)
            continue
        code = path.name.upper() if not path.name.isdigit() else path.name
        seen.add(code)
        folder = known.get(code)
        if folder is None:
            folder = known[code] = CreativeFolder(code=code, folder=path.name, name=code)
            db.add(folder)
        elif not folder.name:
            folder.name = code
        folder.folder = path.name
        try:
            files = _media_files(path)
            stats = [(f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in files]
            notes = _read_notes(path)
            if any(size > MAX_FILE_BYTES for _, size, _ in stats):
                raise FolderError("A file is larger than 500 MB.")
            if any(size == 0 or now - modified / 1e9 < SETTLE_SECONDS for _, size, modified in stats):
                folder.status, folder.error = "copying", ""
                continue
            fingerprint = hashlib.sha256(repr((stats, notes)).encode()).hexdigest()
            if fingerprint != folder.fingerprint or folder.status in ("missing", "error", "copying"):
                notes_changed = bool(folder.fingerprint) and notes != folder.notes
                folder.notes = notes
                _import(db, folder, files)
                if notes_changed:
                    for asset in db.scalars(select(Asset).where(Asset.ref_code == code)):
                        asset.analysis_status = "pending"
                folder.fingerprint = fingerprint
            folder.status, folder.error = ("ready" if files else "empty"), ""
            db.commit()
        except (OSError, FolderError) as exc:
            folder.status, folder.error = "error", str(exc)
            db.commit()
        except IntegrityError:  # the API and the worker scanned the same new file together
            db.rollback()

    for code, folder in known.items():
        if code not in seen:
            folder.status = "missing"
    db.commit()
    linked = link(db)
    return {"folders": len(seen), "ignored": ignored, "linked_ads": linked,
            "waiting_for_analysis": db.scalar(
                select(func.count()).select_from(Asset).where(Asset.analysis_status == "pending"))}


def link(db: Session) -> int:
    """Point every matching ad at its folder's files. Folder files replace downloaded ones."""
    assets: dict[str, list[int]] = {}
    for code, asset_id in db.execute(
            select(Asset.ref_code, Asset.id).where(Asset.source == "folder").order_by(Asset.id)):
        assets.setdefault(code, []).append(asset_id)

    wanted: dict[str, set[int]] = {}
    if assets:
        ads = db.execute(select(Ad.id, Ad.name).join(AdAccount, AdAccount.id == Ad.account_id)).all()
        for ad_id, name in ads:
            found = [code for code in assets if matches(code, ad_id, name)]
            if found:
                # An exact ad-ID folder wins over a code in the name.
                code = ad_id if ad_id in found else sorted(found)[0]
                wanted[ad_id] = set(assets[code])

    folder_ids = select(Asset.id).where(Asset.source == "folder")
    current: dict[str, set[int]] = {}
    for ad_id, asset_id in db.execute(select(AdAsset.ad_id, AdAsset.asset_id)):
        current.setdefault(ad_id, set()).add(asset_id)
    # Drop folder links from ads that no longer match (renamed ad or removed folder).
    stale = [ad for ad in db.scalars(select(AdAsset.ad_id).where(AdAsset.asset_id.in_(folder_ids)).distinct())
             if ad not in wanted]
    if stale:
        db.execute(delete(AdAsset).where(AdAsset.ad_id.in_(stale), AdAsset.asset_id.in_(folder_ids)))
    for ad_id, ids in wanted.items():
        if current.get(ad_id) != ids:
            db.execute(delete(AdAsset).where(AdAsset.ad_id == ad_id))
            db.add_all(AdAsset(ad_id=ad_id, asset_id=i) for i in ids)
    db.commit()
    return len(wanted)


def overview(db: Session) -> list[dict]:
    assets: dict[str, list[Asset]] = {}
    for asset in db.scalars(select(Asset).where(Asset.source == "folder").order_by(Asset.id)):
        assets.setdefault(asset.ref_code, []).append(asset)
    counts = dict(db.execute(
        select(Asset.ref_code, func.count(func.distinct(AdAsset.ad_id)))
        .join(AdAsset, AdAsset.asset_id == Asset.id)
        .where(Asset.source == "folder").group_by(Asset.ref_code)).all())
    ids = [asset.id for group in assets.values() for asset in group]
    progress: dict[int, object] = {}
    if ids:
        progress = dict(db.execute(
            select(AnalysisStage.asset_id, func.max(AnalysisStage.updated_at))
            .where(AnalysisStage.asset_id.in_(ids))
            .group_by(AnalysisStage.asset_id)
        ).all())
    result = []
    for folder in db.scalars(select(CreativeFolder).order_by(CreativeFolder.code.desc())):
        result.append({
            "code": folder.code, "name": folder.name or folder.code,
            "status": folder.status, "error": folder.error,
            "ads": counts.get(folder.code, 0),
            "files": [{"asset_id": a.id, "kind": a.kind, "analysis": a.analysis_status,
                       "detail": a.analysis_error, "progress_at": _progress_stamp(progress.get(a.id))}
                      for a in assets.get(folder.code, [])],
        })
    return result


def _progress_stamp(value) -> str:
    if value is None:
        return ""
    text = value.isoformat(timespec="seconds")
    if text.endswith("Z") or "+" in text:
        return text
    return f"{text}Z"
