"""
Utility helpers — file handling, audio extraction, logging setup.
"""

import os
import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Optional


def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None):
    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        handlers=handlers,
    )


def extract_audio(video_path: str, out_dir: Optional[str] = None) -> str:
    """Extract mono 16kHz WAV from a video file using ffmpeg."""
    video_path = Path(video_path)
    out_dir = Path(out_dir) if out_dir else video_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_path = out_dir / (video_path.stem + ".wav")

    if wav_path.exists():
        return str(wav_path)

    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-ar", "16000", "-ac", "1",
        "-vn", str(wav_path)
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr}")
    return str(wav_path)


def allowed_file(filename: str, allowed: set) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed


def safe_filename(filename: str) -> str:
    import re
    filename = re.sub(r"[^\w.\-]", "_", filename)
    return filename[:128]


def format_duration(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}m {s}s" if m else f"{s}s"
