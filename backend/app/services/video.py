"""Frames, audio and speech from video files. Uses the ffmpeg shipped with imageio-ffmpeg."""

import math
import os
import re
import subprocess
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg

from ..core.settings import get_settings

FRAME_COUNT = 8
OPENING_SECONDS = (0, 1, 2, 3)
FRAME_SIZE = 768


class VideoError(RuntimeError):
    pass


def _ffmpeg(*arguments: str, check: bool = True) -> subprocess.CompletedProcess:
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-nostdin", *arguments]
    try:
        result = subprocess.run(command, capture_output=True, timeout=600, errors="replace", text=True)
    except subprocess.TimeoutExpired as exc:
        raise VideoError("ffmpeg took too long on this file.") from exc
    if check and result.returncode != 0:
        lines = result.stderr.strip().splitlines()
        raise VideoError(f"ffmpeg could not read this file: {lines[-1] if lines else 'unknown error'}")
    return result


def _input(path: Path) -> list[str]:
    # Only local files: a crafted media file must not make ffmpeg fetch from the network.
    return ["-protocol_whitelist", "file,pipe", "-i", str(path)]


def probe(path: Path) -> tuple[float, bool]:
    """Return (duration in seconds, has audio)."""
    output = _ffmpeg(*_input(path), check=False).stderr
    match = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", output)
    if not match or "Video:" not in output:
        raise VideoError("This file is not a readable video.")
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds), "Audio:" in output


def frame_times(duration: float, count: int = FRAME_COUNT) -> list[float]:
    """Dense in the opening seconds (the hook), evenly spread afterwards."""
    last = max(0.0, duration - 0.2)
    times = [float(t) for t in OPENING_SECONDS if t <= last]
    start = times[-1] if times else 0.0
    # No closer than about a second apart: every extra frame costs the model minutes on a CPU.
    remaining = min(count - len(times), math.ceil(last - start))
    if remaining > 0 and last > start:
        step = (last - start) / remaining
        times += [round(start + step * i, 2) for i in range(1, remaining + 1)]
    return sorted(set(times)) or [0.0]


def extract_frames(path: Path, times: list[float], folder: Path) -> list[tuple[float, Path]]:
    frames = []
    scale = f"scale='min({FRAME_SIZE},iw)':'min({FRAME_SIZE},ih)':force_original_aspect_ratio=decrease"
    for index, second in enumerate(times):
        target = folder / f"frame_{index:02d}.jpg"
        _ffmpeg("-ss", f"{second:.2f}", *_input(path), "-frames:v", "1", "-vf", scale, "-y", str(target))
        if target.is_file():
            frames.append((second, target))
    if not frames:
        raise VideoError("No frames could be read from this video.")
    return frames


def extract_audio(path: Path, folder: Path) -> Path:
    target = folder / "audio.wav"
    _ffmpeg(*_input(path), "-vn", "-ac", "1", "-ar", "16000", "-y", str(target))
    return target


@lru_cache(maxsize=1)
def _whisper(name: str):
    folder = get_settings().models_dir / "whisper"
    folder.mkdir(parents=True, exist_ok=True)
    # Keep download caches beside the model, not on the system drive. Must precede the import.
    os.environ.setdefault("HF_HOME", str(get_settings().models_dir / "hf"))
    from faster_whisper import WhisperModel  # slow import, only needed for videos

    return WhisperModel(name, device="cpu", compute_type="int8", download_root=str(folder))


def transcribe(audio: Path, model_name: str = "small") -> dict:
    segments, info = _whisper(model_name).transcribe(str(audio), vad_filter=True)
    lines = [{"start": round(s.start, 1), "text": s.text.strip()} for s in segments if s.text.strip()]
    return {"language": info.language if lines else "", "segments": lines,
            "text": " ".join(line["text"] for line in lines)}
