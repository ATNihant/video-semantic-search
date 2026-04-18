"""
extractor.py — FFmpeg-based video frame extraction utilities.

Provides:
    probe_video           — inspect duration / native FPS via ffprobe
    extract_frames_ffmpeg — pull JPEG frames from a video at a target FPS
    get_image_paths       — list supported images in a directory
    get_video_paths       — list supported videos in a directory
"""

import os
import subprocess
import time
from pathlib import Path

from src.config import (
    FRAMES_PER_SEC,
    FFMPEG_THREADS,
    SUPPORTED_IMAGES,
    SUPPORTED_VIDEOS,
)


# ---------------------------------------------------------------------------
# Directory discovery
# ---------------------------------------------------------------------------

def get_image_paths(folder: str) -> list[str]:
    """Return a sorted list of supported image paths inside *folder*."""
    return sorted(
        os.path.join(folder, f) for f in os.listdir(folder)
        if os.path.splitext(f)[1].lower() in SUPPORTED_IMAGES
    )


def get_video_paths(folder: str) -> list[str]:
    """Return a sorted list of supported video paths inside *folder*."""
    return sorted(
        os.path.join(folder, f) for f in os.listdir(folder)
        if os.path.splitext(f)[1].lower() in SUPPORTED_VIDEOS
    )


# ---------------------------------------------------------------------------
# Video probing
# ---------------------------------------------------------------------------

def probe_video(video_path: str) -> tuple[float, float]:
    """
    Return ``(duration_seconds, native_fps)`` for *video_path* via ffprobe.

    Falls back to ``(0.0, 30.0)`` on any error.
    """
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=duration,r_frame_rate",
        "-of", "csv=p=0",
        video_path,
    ]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL).decode().strip()
        parts = out.split(",")
        num, den = parts[0].split("/")
        fps      = float(num) / float(den)
        duration = float(parts[1]) if len(parts) > 1 and parts[1] else 0.0
        return duration, fps
    except Exception:
        return 0.0, 30.0


# ---------------------------------------------------------------------------
# Frame extraction
# ---------------------------------------------------------------------------

def extract_frames_ffmpeg(
    video_path: str,
    out_dir: str,
    fps_target: float = FRAMES_PER_SEC,
) -> tuple[list[dict], float, float, float]:
    """
    Extract JPEG frames from *video_path* into ``<out_dir>/<video_stem>/``.

    Returns
    -------
    frames : list[dict]
        Each dict has keys: ``frame_path``, ``source_video``, ``timestamp_sec``.
    duration : float
        Video duration in seconds as reported by ffprobe.
    native_fps : float
        Native frame rate of the video stream.
    extract_ms : float
        Wall-clock time spent running FFmpeg (milliseconds).
    """
    video_name = Path(video_path).stem
    video_out  = os.path.join(out_dir, video_name)
    os.makedirs(video_out, exist_ok=True)

    duration, native_fps = probe_video(video_path)
    out_pattern = os.path.join(video_out, "frame_%06d.jpg")

    cmd = [
        "ffmpeg",
        "-threads", str(FFMPEG_THREADS),
        "-i", video_path,
        "-vf", f"fps={fps_target}",
        "-q:v", "2",
        "-start_number", "0",
        "-loglevel", "error",
        "-n",           # never overwrite existing frames
        out_pattern,
    ]

    t0     = time.perf_counter()
    result = subprocess.run(cmd, capture_output=True, text=True)
    extract_ms = (time.perf_counter() - t0) * 1000

    if result.returncode != 0:
        print(f"  ! FFmpeg error: {result.stderr[:300]}")

    frame_files = sorted(Path(video_out).glob("frame_*.jpg"))
    frames = [
        {
            "frame_path":    str(fpath),
            "source_video":  video_path,
            "timestamp_sec": round(i / fps_target, 2),
        }
        for i, fpath in enumerate(frame_files)
    ]

    return frames, duration, native_fps, extract_ms
