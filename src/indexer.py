"""
indexer.py — Orchestrates ingesting images and videos into the Chroma index.

Public API
----------
index_images(image_paths, db, collection)
    Embed and store still images that have not been indexed yet.

index_videos(video_paths, db, collection)
    Extract frames, embed them, and store them for each unprocessed video.
"""

import multiprocessing as mp
import os
import time

import chromadb

from src.config import (
    FRAMES_DIR,
    IMAGE_WORKERS,
    EMBED_WORKERS,
    CHROMA_BATCH_SIZE,
)
from src.embedder import _worker_init, _embed_image_worker, _embed_frame_worker
from src.extractor import extract_frames_ffmpeg
from src.registry import is_processed, mark_processed


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------

def _batch_add(
    collection: chromadb.Collection,
    ids: list[str],
    embeddings: list[list[float]],
    metadatas: list[dict],
    batch_size: int = CHROMA_BATCH_SIZE,
) -> None:
    """Write vectors to *collection* in chunks to respect Chroma's limits."""
    for i in range(0, len(ids), batch_size):
        collection.add(
            ids=ids[i:i + batch_size],
            embeddings=embeddings[i:i + batch_size],
            metadatas=metadatas[i:i + batch_size],
        )


# ---------------------------------------------------------------------------
# Image indexing
# ---------------------------------------------------------------------------

def index_images(
    image_paths: list[str],
    db,
    collection: chromadb.Collection,
) -> None:
    """Embed and index all *image_paths* that are not already in the registry."""
    to_index = [p for p in image_paths if not is_processed(db, p)]
    if not to_index:
        print("  Images: all already indexed.")
        return

    skipped = len(image_paths) - len(to_index)
    print(
        f"  Images: {len(to_index)} to index, {skipped} skipped  "
        f"[{IMAGE_WORKERS} workers — starting pool...]"
    )

    t_total = time.perf_counter()
    ids, embeddings, metadatas = [], [], []
    success = failed = 0

    with mp.Pool(processes=IMAGE_WORKERS, initializer=_worker_init) as pool:
        for i, result in enumerate(
            pool.imap_unordered(_embed_image_worker, to_index), 1
        ):
            path, vec = result
            ids.append(path)
            embeddings.append(vec)
            metadatas.append({
                "path":      path,
                "filename":  os.path.basename(path),
                "type":      "image",
                "source":    path,
                "timestamp": -1.0,
            })
            success += 1
            # progress every 20 files or at the very end
            if i % 20 == 0 or i == len(to_index):
                elapsed = time.perf_counter() - t_total
                print(
                    f"    [{i}/{len(to_index)}]  "
                    f"{elapsed:.1f}s elapsed  "
                    f"{i / elapsed:.1f} img/sec"
                )

    if ids:
        print(f"  Writing {len(ids)} embeddings to index...", end=" ", flush=True)
        t_write = time.perf_counter()
        _batch_add(collection, ids, embeddings, metadatas)
        print(f"{(time.perf_counter() - t_write) * 1000:.0f}ms")
        for path in ids:
            mark_processed(db, path, "image")

    total_sec = time.perf_counter() - t_total
    print(f"""
  Images complete
  Total time : {total_sec:.2f}s
  Indexed    : {success}  |  Failed: {failed}
  Throughput : {success / total_sec:.1f} images/sec
""")


# ---------------------------------------------------------------------------
# Video indexing
# ---------------------------------------------------------------------------

def index_videos(
    video_paths: list[str],
    db,
    collection: chromadb.Collection,
) -> None:
    """Extract frames, embed them, and index all unprocessed *video_paths*."""
    to_index = [p for p in video_paths if not is_processed(db, p)]

    if not video_paths:
        print("  Videos: none found.")
        return
    if not to_index:
        print(f"  Videos: all {len(video_paths)} already indexed.")
        return

    skipped = len(video_paths) - len(to_index)
    print(
        f"  Videos: {len(to_index)} to index, {skipped} skipped  "
        f"[FFmpeg + {EMBED_WORKERS} embed workers — shared pool]"
    )

    total_frames = 0
    total_start  = time.perf_counter()

    # One shared pool for ALL videos — startup cost (~17 s) paid only once.
    print("  Starting worker pool...", end=" ", flush=True)
    t_pool = time.perf_counter()
    with mp.Pool(processes=EMBED_WORKERS, initializer=_worker_init) as pool:
        print(f"ready ({time.perf_counter() - t_pool:.1f}s)")

        for vi, video_path in enumerate(to_index, 1):
            vname = os.path.basename(video_path)
            print(f"\n  [{vi}/{len(to_index)}] {vname}")

            # Step 1 — FFmpeg frame extraction
            frames, duration, native_fps, extract_ms = extract_frames_ffmpeg(
                video_path, FRAMES_DIR
            )
            print(
                f"    Extract : {len(frames)} frames  |  "
                f"{duration:.1f}s @ {native_fps:.0f}fps  |  "
                f"FFmpeg {extract_ms:.0f}ms"
            )

            if not frames:
                print("    No frames — skipping.")
                continue

            # Step 2 — Embed frames using the shared pool (no extra startup)
            t_embed = time.perf_counter()
            path_to_vec: dict[str, list[float]] = {}
            frame_paths = [f["frame_path"] for f in frames]

            for fpath, vec in pool.imap_unordered(_embed_frame_worker, frame_paths):
                path_to_vec[fpath] = vec

            embed_sec = time.perf_counter() - t_embed
            fps_effective = len(path_to_vec) / embed_sec if embed_sec > 0 else 0
            print(
                f"    Embed   : {len(path_to_vec)} frames  |  "
                f"{embed_sec:.2f}s  |  "
                f"{fps_effective:.1f} frames/sec"
            )

            # Step 3 — Batch write to Chroma
            t_write = time.perf_counter()
            ids, embeddings, metadatas = [], [], []
            for fm in frames:
                fp = fm["frame_path"]
                if fp not in path_to_vec:
                    continue
                ids.append(fp)
                embeddings.append(path_to_vec[fp])
                metadatas.append({
                    "path":      fp,
                    "filename":  vname,
                    "type":      "video_frame",
                    "source":    fm["source_video"],
                    "timestamp": fm["timestamp_sec"],
                })

            _batch_add(collection, ids, embeddings, metadatas)
            write_ms = (time.perf_counter() - t_write) * 1000
            print(f"    Write   : {len(ids)} vectors  |  {write_ms:.0f}ms")

            mark_processed(db, video_path, "video", frame_count=len(ids))
            total_frames += len(ids)
            print("    Status  : registered  ✓")

    total_sec = time.perf_counter() - total_start
    print(f"""
  Videos complete
  Total time     : {total_sec:.2f}s  ({total_sec / 60:.1f} min)
  Videos indexed : {len(to_index)}
  Frames indexed : {total_frames}
  Avg throughput : {total_frames / total_sec:.1f} frames/sec
""")
