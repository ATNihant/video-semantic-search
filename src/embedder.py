"""
embedder.py — CLIP-based image/frame embedding utilities.

Two distinct model lifetimes are handled here:

1. **Worker-process model** (``_worker_init`` / ``_embed_*_worker``)
   Loaded once per ``multiprocessing.Pool`` worker at pool startup so that
   the expensive model load is paid exactly once per worker, not once per
   task.

2. **Main-process model** (``load_main_model`` / ``embed_text_cached``)
   Loaded explicitly by the entry-point before any search is performed.
   Text queries are cached via ``functools.lru_cache``.
"""

import functools

import clip
import torch
from PIL import Image

from src.config import CLIP_MODEL


# ---------------------------------------------------------------------------
# Worker-process globals (populated by _worker_init inside each pool worker)
# ---------------------------------------------------------------------------

_worker_model: clip.model.CLIP | None = None
_worker_preprocess = None


def _worker_init() -> None:
    """
    Pool initialiser — runs once per worker process at startup.

    Kept deliberately silent (no prints) to avoid polluting the parent's
    stdout from every worker.
    """
    global _worker_model, _worker_preprocess
    _worker_model, _worker_preprocess = clip.load(CLIP_MODEL)
    _worker_model.eval()


def _embed_frame_worker(frame_path: str) -> tuple[str, list[float]]:
    """Embed a single frame image and return ``(frame_path, embedding)``."""
    img = _worker_preprocess(
        Image.open(frame_path).convert("RGB")
    ).unsqueeze(0)
    with torch.no_grad():
        vec = _worker_model.encode_image(img).squeeze()
        vec = vec / vec.norm()
    return frame_path, vec.numpy().tolist()


def _embed_image_worker(image_path: str) -> tuple[str, list[float]]:
    """Embed a single still image and return ``(image_path, embedding)``."""
    img = _worker_preprocess(
        Image.open(image_path).convert("RGB")
    ).unsqueeze(0)
    with torch.no_grad():
        vec = _worker_model.encode_image(img).squeeze()
        vec = vec / vec.norm()
    return image_path, vec.numpy().tolist()


# ---------------------------------------------------------------------------
# Main-process model (used for text queries in the search path)
# ---------------------------------------------------------------------------

_main_model = None
_main_preprocess = None


def load_main_model() -> None:
    """Load the CLIP model into the main process. Call once at startup."""
    global _main_model, _main_preprocess
    _main_model, _main_preprocess = clip.load(CLIP_MODEL)
    _main_model.eval()


@functools.lru_cache(maxsize=128)
def embed_text_cached(query: str):
    """
    Embed *query* with the main-process CLIP model.

    Results are LRU-cached so that repeated identical queries are free.
    """
    if _main_model is None:
        raise RuntimeError("Call load_main_model() before embed_text_cached().")
    tokens = clip.tokenize([query])
    with torch.no_grad():
        vec = _main_model.encode_text(tokens).squeeze()
        vec = vec / vec.norm()
    return vec.numpy()
