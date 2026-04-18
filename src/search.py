"""
search.py — Query the Chroma vector index with CLIP text embeddings.

Public API
----------
search(collection, query_text, top_k, filter_type)
    Return the top-k nearest neighbours for a free-text query.

search_diverse(collection, query_text, top_k, max_per_source, filter_type)
    Same as search but caps results per source file to promote variety.

print_results(query, metadatas, distances, timing, collection, diverse)
    Pretty-print search results with similarity bars and timing info.
"""

import time

import chromadb

from src.embedder import embed_text_cached


# ---------------------------------------------------------------------------
# Core search
# ---------------------------------------------------------------------------

def search(
    collection: chromadb.Collection,
    query_text: str,
    top_k: int = 5,
    filter_type: str | None = None,
) -> tuple[list[dict], list[float], dict]:
    """
    Embed *query_text* and retrieve the *top_k* nearest items.

    Parameters
    ----------
    collection:
        The active Chroma collection to query.
    query_text:
        Free-text search query (e.g. ``"a red t-shirt"``).
    top_k:
        Maximum number of results to return.
    filter_type:
        Optional Chroma ``where`` filter value for the ``type`` field
        (e.g. ``"image"`` or ``"video_frame"``).

    Returns
    -------
    metadatas, distances, timing
    """
    count = collection.count()
    if count == 0:
        print("Index is empty.")
        return [], [], {}

    t_embed   = time.perf_counter()
    query_vec = embed_text_cached(query_text)
    embed_ms  = (time.perf_counter() - t_embed) * 1000

    where = {"type": {"$eq": filter_type}} if filter_type else None

    t_query = time.perf_counter()
    results = collection.query(
        query_embeddings=[query_vec.tolist()],
        n_results=min(top_k, count),
        where=where,
    )
    query_ms = (time.perf_counter() - t_query) * 1000

    timing = {
        "embed_ms": embed_ms,
        "query_ms": query_ms,
        "total_ms": embed_ms + query_ms,
    }
    return results["metadatas"][0], results["distances"][0], timing


def search_diverse(
    collection: chromadb.Collection,
    query_text: str,
    top_k: int = 5,
    max_per_source: int = 2,
    filter_type: str | None = None,
) -> tuple[list[dict], list[float], dict]:
    """
    Like :func:`search` but caps the number of results from each source file.

    Fetches ``top_k * 5`` candidates first then greedily selects up to
    *max_per_source* results per unique ``source`` path.
    """
    metas, dists, timing = search(
        collection, query_text,
        top_k=top_k * 5,
        filter_type=filter_type,
    )
    seen_sources: dict[str, int] = {}
    filtered_metas, filtered_dists = [], []

    for meta, dist in zip(metas, dists):
        src   = meta["source"]
        count = seen_sources.get(src, 0)
        if count < max_per_source:
            filtered_metas.append(meta)
            filtered_dists.append(dist)
            seen_sources[src] = count + 1
        if len(filtered_metas) == top_k:
            break

    timing["sources_seen"]    = len(seen_sources)
    timing["candidates_used"] = len(metas)
    return filtered_metas, filtered_dists, timing


# ---------------------------------------------------------------------------
# Result display
# ---------------------------------------------------------------------------

def print_results(
    query: str,
    metadatas: list[dict],
    distances: list[float],
    timing: dict,
    collection: chromadb.Collection,
    diverse: bool = False,
) -> None:
    """Pretty-print search results with a similarity bar and timing breakdown."""
    print(f"\nQuery : '{query}'")
    suffix = (
        f"  |  {timing['sources_seen']} sources / "
        f"{timing['candidates_used']} candidates"
        if diverse and "sources_seen" in timing
        else ""
    )
    print(
        f"Timing: embed {timing['embed_ms']:.1f}ms  |  "
        f"lookup {timing['query_ms']:.1f}ms  |  "
        f"total {timing['total_ms']:.1f}ms  |  "
        f"index {collection.count()}{suffix}"
    )
    print("-" * 60)

    if not metadatas:
        print("  No results found.")
        return

    for i, (meta, dist) in enumerate(zip(metadatas, distances), 1):
        score = 1 - dist
        bar   = "#" * int(max(score, 0) * 20)
        label = (
            f"[video] {meta['filename']}  @ {meta['timestamp']:.1f}s"
            if meta["type"] == "video_frame"
            else f"[image] {meta['filename']}"
        )
        print(f"  {i:>2}. {score:.3f} [{bar:<20}]  {label}")
