"""Creative files on local disk. Swap this module to move to Drive or cloud storage."""

from pathlib import Path

from ..core.settings import get_settings

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov"}


def root() -> Path:
    return get_settings().storage_dir.resolve()


def stem_for(platform: str, external_id: str) -> Path:
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in external_id)[:150]
    return root() / platform / safe


def relative(path: Path) -> str:
    return path.resolve().relative_to(root()).as_posix()


def resolve(relative_path: str) -> Path | None:
    """Return the file for a stored path, refusing anything outside the storage folder."""
    if not relative_path:
        return None
    path = (root() / relative_path).resolve()
    if not path.is_relative_to(root()) or not path.is_file():
        return None
    return path
