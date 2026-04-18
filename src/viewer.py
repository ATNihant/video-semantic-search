"""
viewer.py — Streamlit UI for video-semantic-search.

Run with:
    streamlit run src/viewer.py

Tabs
----
🔍 Search   — semantic search with image/video frame previews
📂 Upload   — upload new images / videos and trigger indexing
📊 Library  — browse indexed files and registry stats
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import time
from pathlib import Path

import chromadb
import streamlit as st

# ---------------------------------------------------------------------------
# Page config — must be the VERY FIRST Streamlit call
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Visual Search",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Resolve project root (this file lives inside src/)
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Inject custom CSS
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* ── Base ── */
    .stApp {
        background: #18181b;
        color: #f4f4f5;
    }

    /* ── Hide default Streamlit chrome ── */
    #MainMenu, footer, header { visibility: hidden; }

    /* ── Top banner ── */
    .hero-banner {
        background: #27272a;
        border-bottom: 1px solid #3f3f46;
        padding: 1.4rem 2rem 1.1rem;
        margin: -1rem -1rem 1.5rem;
        display: flex;
        align-items: center;
        gap: 1rem;
    }
    .hero-title {
        font-size: 1.6rem;
        font-weight: 700;
        color: #f4f4f5;
        margin: 0;
        letter-spacing: -0.3px;
    }
    .hero-title span {
        color: #f59e0b;
    }
    .hero-sub {
        font-size: 0.82rem;
        color: #71717a;
        margin: 0;
    }

    /* ── Tab strip ── */
    .stTabs [data-baseweb="tab-list"] {
        background: #27272a;
        border-radius: 10px;
        padding: 4px;
        gap: 3px;
        border: 1px solid #3f3f46;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 7px;
        color: #a1a1aa;
        font-weight: 500;
        font-size: 0.88rem;
        padding: 6px 20px;
    }
    .stTabs [aria-selected="true"] {
        background: #f59e0b !important;
        color: #18181b !important;
        font-weight: 600 !important;
    }
    .stTabs [data-baseweb="tab-highlight"] { display: none; }
    .stTabs [data-baseweb="tab-border"]    { display: none; }

    /* ── Result card ── */
    .result-card {
        background: #27272a;
        border: 1px solid #3f3f46;
        border-radius: 12px;
        padding: 10px;
        transition: transform .15s ease, border-color .15s ease, box-shadow .15s ease;
        cursor: default;
    }
    .result-card:hover {
        transform: translateY(-3px);
        border-color: #f59e0b;
        box-shadow: 0 6px 24px rgba(245,158,11,0.15);
    }
    .card-label {
        font-size: 0.72rem;
        color: #a1a1aa;
        margin-top: 7px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .score-pill {
        display: inline-block;
        background: #f59e0b;
        color: #18181b;
        font-size: 0.68rem;
        font-weight: 700;
        padding: 2px 8px;
        border-radius: 20px;
        margin-top: 5px;
    }
    .type-badge {
        display: inline-block;
        font-size: 0.62rem;
        font-weight: 600;
        padding: 2px 7px;
        border-radius: 10px;
        margin-left: 4px;
    }
    .badge-image { background: #0d9488; color: #f0fdfa; }
    .badge-video { background: #ea580c; color: #fff7ed; }

    /* ── Search bar ── */
    .stTextInput > div > div > input {
        background: #27272a !important;
        border: 1.5px solid #52525b !important;
        border-radius: 10px !important;
        color: #f4f4f5 !important;
        font-size: 1rem !important;
        padding: 0.6rem 1rem !important;
    }
    .stTextInput > div > div > input:focus {
        border-color: #f59e0b !important;
        box-shadow: 0 0 0 3px rgba(245,158,11,0.18) !important;
    }
    .stTextInput > div > div > input::placeholder {
        color: #71717a !important;
    }

    /* ── Slider ── */
    .stSlider > div { padding: 0; }

    /* ── Buttons ── */
    .stButton > button {
        background: #f59e0b;
        color: #18181b;
        border: none;
        border-radius: 9px;
        font-weight: 700;
        font-size: 0.88rem;
        padding: 0.5rem 1.4rem;
        transition: background .15s ease, transform .15s ease;
    }
    .stButton > button:hover {
        background: #fbbf24;
        transform: translateY(-1px);
    }

    /* ── Select / dropdown ── */
    .stSelectbox > div > div {
        background: #27272a !important;
        border: 1.5px solid #52525b !important;
        border-radius: 9px !important;
        color: #f4f4f5 !important;
    }

    /* ── Toggle ── */
    .stToggle > label { color: #d4d4d8; }

    /* ── Upload area ── */
    [data-testid="stFileUploader"] {
        background: #27272a;
        border: 2px dashed #52525b;
        border-radius: 12px;
        padding: 1rem;
        transition: border-color .2s;
    }
    [data-testid="stFileUploader"]:hover {
        border-color: #f59e0b;
    }

    /* ── Progress ── */
    .stProgress > div > div { background: #f59e0b; }

    /* ── Stat card ── */
    .stat-card {
        background: #27272a;
        border: 1px solid #3f3f46;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        text-align: center;
    }
    .stat-number {
        font-size: 2rem;
        font-weight: 700;
        color: #f59e0b;
    }
    .stat-label {
        font-size: 0.78rem;
        color: #71717a;
        margin-top: 4px;
    }

    /* ── Divider ── */
    .section-divider {
        border: none;
        border-top: 1px solid rgba(99,102,241,0.12);
        margin: 1.2rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Hero banner
# ---------------------------------------------------------------------------

st.markdown(
    """
    <div class="hero-banner">
        <div>
            <p class="hero-title"><span>⬡</span> Visual Search</p>
            <p class="hero-sub">CLIP-powered semantic search across images &amp; videos</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Lazy-load heavy objects (cached for the session)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading CLIP model…")
def _load_model():
    """Load CLIP into the main process exactly once."""
    import sys
    sys.path.insert(0, str(ROOT))          # ensure src imports resolve
    from src.embedder import load_main_model
    load_main_model()
    return True


@st.cache_resource(show_spinner="Connecting to index…")
def _get_collection():
    import sys
    sys.path.insert(0, str(ROOT))
    from src.config import INDEX_DIR
    client = chromadb.PersistentClient(path=str(ROOT / INDEX_DIR))
    return client.get_or_create_collection(
        "frames", metadata={"hnsw:space": "cosine"}
    )


@st.cache_resource(show_spinner="Opening registry…")
def _get_db():
    import sys
    sys.path.insert(0, str(ROOT))
    from src.registry import get_db
    return get_db()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

import sys
sys.path.insert(0, str(ROOT))

from src.config import (
    IMAGES_DIR, VIDEOS_DIR, FRAMES_DIR,
    SUPPORTED_IMAGES, SUPPORTED_VIDEOS,
)


def _abs(rel: str) -> Path:
    """Turn a config-relative path into an absolute path."""
    p = Path(rel)
    return p if p.is_absolute() else ROOT / p


def _save_upload(uploaded_file, dest_dir: str) -> Path:
    dest = _abs(dest_dir) / uploaded_file.name
    with open(dest, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return dest


def _run_indexing(image_paths: list, video_paths: list, status_placeholder):
    """Run indexing in-process and stream status messages."""
    from src.indexer import index_images, index_videos
    db         = _get_db()
    collection = _get_collection()

    with status_placeholder.container():
        if image_paths:
            with st.spinner(f"Indexing {len(image_paths)} image(s)…"):
                index_images([str(p) for p in image_paths], db, collection)
        if video_paths:
            with st.spinner(f"Indexing {len(video_paths)} video(s) · extracting frames…"):
                index_videos([str(p) for p in video_paths], db, collection)

    # Invalidate cached counts
    _get_collection.clear()


def _run_search(query: str, top_k: int, diverse: bool, max_per_source: int, filter_type):
    from src.search import search, search_diverse
    collection = _get_collection()
    ft = filter_type if filter_type != "All" else None
    if diverse:
        return search_diverse(collection, query, top_k=top_k,
                              max_per_source=max_per_source, filter_type=ft)
    return search(collection, query, top_k=top_k, filter_type=ft)


def _registry_rows() -> list[tuple]:
    db = _get_db()
    return db.execute(
        "SELECT path, file_type, mtime, size_bytes, frame_count, indexed_at "
        "FROM processed_files ORDER BY indexed_at DESC"
    ).fetchall()


def _index_stats() -> dict:
    rows = _get_db().execute(
        "SELECT file_type, COUNT(*), SUM(frame_count) "
        "FROM processed_files GROUP BY file_type"
    ).fetchall()
    stats = {"images": 0, "videos": 0, "frames": 0, "vectors": 0}
    for ftype, count, frames in rows:
        if ftype == "image":
            stats["images"] = count
        else:
            stats["videos"] = count
            stats["frames"] = int(frames or 0)
    try:
        stats["vectors"] = _get_collection().count()
    except Exception:
        pass
    return stats


# ---------------------------------------------------------------------------
# Boot (load model & index once)
# ---------------------------------------------------------------------------

_load_model()
collection = _get_collection()
db         = _get_db()

# ---------------------------------------------------------------------------
# Tab layout
# ---------------------------------------------------------------------------

tab_search, tab_upload, tab_library = st.tabs(
    ["🔍  Search", "📂  Upload & Index", "📊  Library"]
)

# ═══════════════════════════════════════════════════════════════════════════
# TAB 1 — SEARCH
# ═══════════════════════════════════════════════════════════════════════════

with tab_search:
    # ── Query bar ──────────────────────────────────────────────────────────
    q_col, btn_col = st.columns([5, 1])
    with q_col:
        query = st.text_input(
            "query",
            placeholder="e.g. a red t-shirt, person walking outdoors, food on a table…",
            label_visibility="collapsed",
            key="search_query",
        )
    with btn_col:
        search_btn = st.button("Search", use_container_width=True)

    # ── Options row ─────────────────────────────────────────────────────────
    opt1, opt2, opt3, opt4 = st.columns([2, 2, 2, 2])
    with opt1:
        top_k = st.slider("Results", 1, 30, 12, key="top_k")
    with opt2:
        filter_type = st.selectbox(
            "Filter", ["All", "image", "video_frame"], key="filter_type"
        )
    with opt3:
        diverse = st.toggle("Diverse results", value=True, key="diverse")
    with opt4:
        max_per_src = st.slider("Max per source", 1, 10, 3, key="max_per_src",
                                disabled=not diverse)

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # ── Run search ──────────────────────────────────────────────────────────
    if (search_btn or query) and query.strip():
        vec_count = collection.count()
        if vec_count == 0:
            st.warning("The index is empty — upload some files first.")
        else:
            with st.spinner("Searching…"):
                try:
                    metas, dists, timing = _run_search(
                        query.strip(), top_k, diverse, max_per_src, filter_type
                    )
                except Exception as exc:
                    st.error(f"Search error: {exc}")
                    metas, dists, timing = [], [], {}

            if not metas:
                st.info("No results found for that query.")
            else:
                # ── Timing pill ────────────────────────────────────────────
                t_info = (
                    f"**{len(metas)}** results &nbsp;·&nbsp; "
                    f"embed `{timing.get('embed_ms', 0):.0f}ms` &nbsp;·&nbsp; "
                    f"lookup `{timing.get('query_ms', 0):.0f}ms` &nbsp;·&nbsp; "
                    f"total `{timing.get('total_ms', 0):.0f}ms` &nbsp;·&nbsp; "
                    f"index size `{vec_count}`"
                )
                if diverse and "sources_seen" in timing:
                    t_info += (
                        f" &nbsp;·&nbsp; "
                        f"`{timing['sources_seen']}` sources / "
                        f"`{timing['candidates_used']}` candidates"
                    )
                st.markdown(t_info)

                # ── Result grid — 4 columns ────────────────────────────────
                COLS = 4
                rows_iter = [metas[i:i+COLS] for i in range(0, len(metas), COLS)]
                dists_iter = [dists[i:i+COLS] for i in range(0, len(dists), COLS)]

                for row_metas, row_dists in zip(rows_iter, dists_iter):
                    cols = st.columns(COLS)
                    for col, meta, dist in zip(cols, row_metas, row_dists):
                        score = max(0.0, 1 - dist)
                        img_path = Path(meta["path"])
                        is_video_frame = meta["type"] == "video_frame"
                        badge_cls  = "badge-video" if is_video_frame else "badge-image"
                        badge_text = "video" if is_video_frame else "image"

                        with col:
                            st.markdown('<div class="result-card">', unsafe_allow_html=True)
                            if img_path.exists():
                                st.image(
                                    str(img_path),
                                    width="stretch",
                                )
                            else:
                                st.markdown(
                                    "🖼️ *preview unavailable*",
                                    help=str(img_path),
                                )

                            label = meta["filename"]
                            ts_str = (
                                f" @ {meta['timestamp']:.1f}s"
                                if is_video_frame and meta.get("timestamp", -1) >= 0
                                else ""
                            )
                            st.markdown(
                                f'<p class="card-label" title="{label}">'
                                f'{label}{ts_str}</p>'
                                f'<span class="score-pill">{score:.3f}</span>'
                                f'<span class="type-badge {badge_cls}">{badge_text}</span>',
                                unsafe_allow_html=True,
                            )
                            st.markdown("</div>", unsafe_allow_html=True)

    elif not query.strip() and collection.count() > 0:
        st.markdown(
            '<p style="color:#71717a;text-align:center;padding:3rem 0">Type a query above to start searching…</p>',
            unsafe_allow_html=True,
        )

# ═══════════════════════════════════════════════════════════════════════════
# TAB 2 — UPLOAD & INDEX
# ═══════════════════════════════════════════════════════════════════════════

with tab_upload:
    left, right = st.columns([3, 2], gap="large")

    with left:
        st.markdown("#### Upload files")
        st.markdown(
            '<p style="color:#71717a;font-size:0.83rem">Files are saved to '
            '<code>data/images/</code> or <code>data/videos/</code> and indexed immediately.</p>',
            unsafe_allow_html=True,
        )

        all_exts = (
            [e.lstrip(".") for e in SUPPORTED_IMAGES]
            + [e.lstrip(".") for e in SUPPORTED_VIDEOS]
        )
        uploaded = st.file_uploader(
            "Drop images or videos here",
            type=all_exts,
            accept_multiple_files=True,
            label_visibility="collapsed",
            key="file_uploader",
        )

        if uploaded:
            img_files  = [f for f in uploaded if Path(f.name).suffix.lower() in SUPPORTED_IMAGES]
            vid_files  = [f for f in uploaded if Path(f.name).suffix.lower() in SUPPORTED_VIDEOS]

            st.markdown(
                f"**{len(img_files)}** image(s) &nbsp;·&nbsp; **{len(vid_files)}** video(s) selected"
            )

            if st.button("⚡ Index now", key="index_btn"):
                saved_images, saved_videos = [], []

                prog = st.progress(0, text="Saving uploads…")
                total = len(uploaded)

                for i, f in enumerate(uploaded):
                    suffix = Path(f.name).suffix.lower()
                    if suffix in SUPPORTED_IMAGES:
                        saved_images.append(_save_upload(f, IMAGES_DIR))
                    elif suffix in SUPPORTED_VIDEOS:
                        saved_videos.append(_save_upload(f, VIDEOS_DIR))
                    prog.progress((i + 1) / total,
                                  text=f"Saved {f.name}")

                prog.progress(1.0, text="Files saved — starting indexer…")

                status_box = st.empty()
                _run_indexing(saved_images, saved_videos, status_box)

                st.success(
                    f"✅ Indexed {len(saved_images)} image(s) and "
                    f"{len(saved_videos)} video(s) successfully!"
                )
                st.balloons()

    with right:
        st.markdown("#### Quick stats")
        stats = _index_stats()

        s1, s2 = st.columns(2)
        with s1:
            st.markdown(
                f'<div class="stat-card">'
                f'<div class="stat-number">{stats["images"]}</div>'
                f'<div class="stat-label">Images indexed</div></div>',
                unsafe_allow_html=True,
            )
        with s2:
            st.markdown(
                f'<div class="stat-card">'
                f'<div class="stat-number">{stats["videos"]}</div>'
                f'<div class="stat-label">Videos indexed</div></div>',
                unsafe_allow_html=True,
            )

        st.markdown("")  # spacer

        s3, s4 = st.columns(2)
        with s3:
            st.markdown(
                f'<div class="stat-card">'
                f'<div class="stat-number">{stats["frames"]}</div>'
                f'<div class="stat-label">Frames extracted</div></div>',
                unsafe_allow_html=True,
            )
        with s4:
            st.markdown(
                f'<div class="stat-card">'
                f'<div class="stat-number">{stats["vectors"]}</div>'
                f'<div class="stat-label">Vectors in index</div></div>',
                unsafe_allow_html=True,
            )

        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
        st.markdown("#### Re-index existing data")
        st.markdown(
            '<p style="color:#64748b;font-size:0.83rem">'
            "Run the full indexer on everything in the data directories. "
            "Already-processed files are skipped automatically.</p>",
            unsafe_allow_html=True,
        )
        if st.button("🔄 Re-index all", key="reindex_btn"):
            from src.extractor import get_image_paths, get_video_paths
            imgs = [Path(p) for p in get_image_paths(str(_abs(IMAGES_DIR)))]
            vids = [Path(p) for p in get_video_paths(str(_abs(VIDEOS_DIR)))]
            status_box2 = st.empty()
            _run_indexing(imgs, vids, status_box2)
            st.success("Re-index complete!")
            _get_collection.clear()

# ═══════════════════════════════════════════════════════════════════════════
# TAB 3 — LIBRARY
# ═══════════════════════════════════════════════════════════════════════════

with tab_library:
    st.markdown("#### Indexed files")

    rows = _registry_rows()

    if not rows:
        st.info("Nothing indexed yet — upload some files in the Upload tab.")
    else:
        # ── Filter ──────────────────────────────────────────────────────────
        fcol1, fcol2 = st.columns([2, 6])
        with fcol1:
            lib_filter = st.selectbox(
                "Show",
                ["All", "Images only", "Videos only"],
                key="lib_filter",
                label_visibility="collapsed",
            )

        filtered = rows
        if lib_filter == "Images only":
            filtered = [r for r in rows if r[1] == "image"]
        elif lib_filter == "Videos only":
            filtered = [r for r in rows if r[1] == "video"]

        st.markdown(
            f'<p style="color:#71717a;font-size:0.82rem">'
            f'{len(filtered)} file(s)</p>',
            unsafe_allow_html=True,
        )

        # ── Grid preview ────────────────────────────────────────────────────
        LCOLS = 5
        lib_rows = [filtered[i:i+LCOLS] for i in range(0, len(filtered), LCOLS)]

        for batch in lib_rows:
            cols = st.columns(LCOLS)
            for col, (path, ftype, mtime, size_bytes, frame_count, indexed_at) in zip(cols, batch):
                fpath = Path(path)
                with col:
                    st.markdown('<div class="result-card">', unsafe_allow_html=True)
                    if ftype == "image" and fpath.exists():
                        st.image(str(fpath), width="stretch")
                    elif ftype == "video":
                        # Show first extracted frame as thumbnail if available
                        stem       = fpath.stem
                        frame_dir  = _abs(FRAMES_DIR) / stem
                        first_frame = next(frame_dir.glob("frame_*.jpg"), None) if frame_dir.exists() else None
                        if first_frame:
                            st.image(str(first_frame), width="stretch")
                        else:
                            st.markdown(
                                '<div style="background:#3f3f46;border-radius:8px;'
                                'height:90px;display:flex;align-items:center;'
                                'justify-content:center;font-size:2rem;">🎬</div>',
                                unsafe_allow_html=True,
                            )
                    else:
                        st.markdown("🖼️")

                    name = fpath.name
                    badge_cls  = "badge-video" if ftype == "video" else "badge-image"
                    badge_text = ftype
                    size_kb    = f"{size_bytes / 1024:.0f} KB" if size_bytes else "?"
                    frames_str = f" · {int(frame_count or 0)} frames" if ftype == "video" else ""

                    st.markdown(
                        f'<p class="card-label" title="{path}">{name}</p>'
                        f'<span class="type-badge {badge_cls}">{badge_text}</span>'
                        f'<p style="color:#71717a;font-size:0.68rem;margin-top:4px">'
                        f'{size_kb}{frames_str}</p>',
                        unsafe_allow_html=True,
                    )
                    st.markdown("</div>", unsafe_allow_html=True)
