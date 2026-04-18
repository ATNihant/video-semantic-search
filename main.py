"""
main.py — Unified entry point for video-semantic-search.

Usage
-----
    python main.py                  # launch the Streamlit UI  (default)
    python main.py ui               # same as above
    python main.py index            # run the CLI indexer + demo search
    python main.py index --no-demo  # index only, skip demo queries

Commands
--------
  ui      Start the Streamlit visual-search interface.
          The browser opens automatically at http://localhost:8501

  index   Headless CLI pipeline:
            1. Load CLIP
            2. Open SQLite registry & Chroma vector store
            3. Discover images / videos in data/
            4. Index any new or changed files (skips up-to-date ones)
            5. Run a small set of demo queries (pass --no-demo to skip)
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

HERE = Path(__file__).resolve().parent


def _streamlit_exe() -> Path:
    """Return the path to the streamlit executable inside the virtual env."""
    # Works on Windows (clip_env\\Scripts\\streamlit.exe) and Unix (clip_env/bin/streamlit)
    for candidate in (
        HERE / "clip_env" / "Scripts" / "streamlit.exe",
        HERE / "clip_env" / "bin" / "streamlit",
    ):
        if candidate.exists():
            return candidate
    # Fall back to whatever is on PATH
    return Path("streamlit")


# ---------------------------------------------------------------------------
# Sub-command: ui
# ---------------------------------------------------------------------------

def cmd_ui(args: argparse.Namespace) -> None:
    """Launch the Streamlit viewer and open the browser automatically."""
    viewer = HERE / "src" / "viewer.py"
    exe    = _streamlit_exe()

    print(f"Starting Visual Search UI…")
    print(f"  → http://localhost:{args.port}")
    print("  (Press Ctrl+C to stop)\n")

    cmd = [
        str(exe), "run", str(viewer),
        "--server.port", str(args.port),
        "--server.headless", "false",   # let Streamlit open the browser
        "--browser.gatherUsageStats", "false",
    ]

    try:
        subprocess.run(cmd, check=False)
    except KeyboardInterrupt:
        print("\nStopped.")


# ---------------------------------------------------------------------------
# Sub-command: index
# ---------------------------------------------------------------------------

def cmd_index(args: argparse.Namespace) -> None:
    """Headless indexer + optional demo search."""
    import chromadb

    from src.config import INDEX_DIR, IMAGES_DIR, VIDEOS_DIR
    from src.embedder import load_main_model
    from src.extractor import get_image_paths, get_video_paths
    from src.indexer import index_images, index_videos
    from src.registry import get_db, registry_summary
    from src.search import print_results, search, search_diverse

    # ------------------------------------------------------------------
    # 1. Load CLIP model (main process; workers load their own copy)
    # ------------------------------------------------------------------
    print("Loading CLIP model...", end=" ", flush=True)
    t0 = time.perf_counter()
    load_main_model()
    print(f"done ({time.perf_counter() - t0:.2f}s)")

    # ------------------------------------------------------------------
    # 2. Open registry & vector store
    # ------------------------------------------------------------------
    db     = get_db()
    client = chromadb.PersistentClient(path=INDEX_DIR)
    collection = client.get_or_create_collection(
        "frames",
        metadata={"hnsw:space": "cosine"},
    )

    # ------------------------------------------------------------------
    # 3. Discover media files
    # ------------------------------------------------------------------
    image_paths = get_image_paths(IMAGES_DIR)
    video_paths = get_video_paths(VIDEOS_DIR)

    cpu = mp.cpu_count()
    print(f"\nFound {len(image_paths)} images, {len(video_paths)} videos  "
          f"(CPU cores: {cpu})")
    registry_summary(db)

    # ------------------------------------------------------------------
    # 4. Index
    # ------------------------------------------------------------------
    print("\n--- INDEXING ---")
    index_images(image_paths, db, collection)
    index_videos(video_paths, db, collection)
    print(f"\nTotal index size: {collection.count()} items")

    # ------------------------------------------------------------------
    # 5. Demo queries (optional)
    # ------------------------------------------------------------------
    if args.no_demo:
        return

    queries = [
        "a red t-shirt",
        "person walking outdoors",
        "food on a table",
    ]

    print("\n" + "=" * 60)
    print("STANDARD SEARCH")
    print("=" * 60)
    standard_totals = []
    for q in queries:
        metas, dists, timing = search(collection, q, top_k=5)
        print_results(q, metas, dists, timing, collection)
        standard_totals.append(timing["total_ms"])

    if standard_totals:
        print(
            f"\nStandard  avg {sum(standard_totals) / len(standard_totals):.1f}ms  |  "
            f"fastest {min(standard_totals):.1f}ms  |  "
            f"slowest {max(standard_totals):.1f}ms"
        )

    print("\n" + "=" * 60)
    print("DIVERSE SEARCH  (max 2 per source)")
    print("=" * 60)
    diverse_totals = []
    for q in queries:
        metas, dists, timing = search_diverse(
            collection, q, top_k=5, max_per_source=2
        )
        print_results(q, metas, dists, timing, collection, diverse=True)
        diverse_totals.append(timing["total_ms"])

    if diverse_totals:
        print(
            f"\nDiverse  avg {sum(diverse_totals) / len(diverse_totals):.1f}ms  |  "
            f"fastest {min(diverse_totals):.1f}ms  |  "
            f"slowest {max(diverse_totals):.1f}ms"
        )


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python main.py",
        description="Video semantic search — powered by CLIP + ChromaDB",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  python main.py                  # open the UI
  python main.py ui --port 8080   # open the UI on a custom port
  python main.py index            # index files and run demo queries
  python main.py index --no-demo  # index only
        """,
    )

    sub = parser.add_subparsers(dest="command")

    # ── ui ──────────────────────────────────────────────────────────────────
    ui_p = sub.add_parser("ui", help="Launch the Streamlit visual-search UI")
    ui_p.add_argument(
        "--port", type=int, default=8501,
        help="Port for the Streamlit server (default: 8501)"
    )

    # ── index ────────────────────────────────────────────────────────────────
    idx_p = sub.add_parser("index", help="Run the headless indexer pipeline")
    idx_p.add_argument(
        "--no-demo", action="store_true",
        help="Skip the demo search queries after indexing"
    )

    return parser


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    mp.freeze_support()  # required on Windows when using multiprocessing

    parser = build_parser()
    args   = parser.parse_args()

    # Default to 'ui' when no sub-command is given
    if args.command is None:
        args.command = "ui"
        args.port    = 8501

    if args.command == "ui":
        cmd_ui(args)
    elif args.command == "index":
        cmd_index(args)
    else:
        parser.print_help()
        sys.exit(1)
