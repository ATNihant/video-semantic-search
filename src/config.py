"""
config.py — Project-wide constants and directory paths.

All other modules import from here so that changing a path or tuning
a hyperparameter only requires editing one file.
"""

import multiprocessing as mp
import os

# ---------------------------------------------------------------------------
# Directory paths
# ---------------------------------------------------------------------------

IMAGES_DIR = "data/images"
VIDEOS_DIR = "data/videos"
FRAMES_DIR = "data/frames"
INDEX_DIR  = "index/chroma_db"
DB_PATH    = "index/registry.db"

# ---------------------------------------------------------------------------
# Supported media extensions
# ---------------------------------------------------------------------------

SUPPORTED_IMAGES = {".jpg", ".jpeg", ".png", ".webp"}
SUPPORTED_VIDEOS = {".mp4", ".mov", ".mkv", ".avi"}

# ---------------------------------------------------------------------------
# CLIP model
# ---------------------------------------------------------------------------

CLIP_MODEL = "ViT-B/32"

# ---------------------------------------------------------------------------
# Extraction & embedding tuning
# ---------------------------------------------------------------------------

FRAMES_PER_SEC = 1          # frames extracted per second of video
FFMPEG_THREADS = 2          # FFmpeg internal thread count

# Smart worker count:
#   images  — half cores (process-startup overhead dominates on small batches)
#   videos  — most cores  (FFmpeg is the bottleneck; embed workers stay busy)
IMAGE_WORKERS = max(1, mp.cpu_count() // 2)
EMBED_WORKERS = max(1, mp.cpu_count() - 1)

# Chroma batch size when writing vectors
CHROMA_BATCH_SIZE = 200

# ---------------------------------------------------------------------------
# Ensure directories exist at import time
# ---------------------------------------------------------------------------

for _d in (IMAGES_DIR, VIDEOS_DIR, FRAMES_DIR, INDEX_DIR):
    os.makedirs(_d, exist_ok=True)
