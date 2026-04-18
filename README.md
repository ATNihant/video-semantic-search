# 🔍 Video Semantic Search

CLIP-powered semantic search across your local image and video library.
Type a plain-English query like *"a red t-shirt"* or *"person walking outdoors"* and instantly see the most relevant images and video frames — no metadata or manual tagging required.

---

## Features

- **Semantic search** — natural-language queries matched via [OpenAI CLIP](https://github.com/openai/CLIP) embeddings
- **Images & videos** — indexes still images (JPEG, PNG, WebP) and extracts frames from videos (MP4, MOV, MKV, AVI)
- **Fast & incremental** — already-indexed files are skipped automatically (SQLite registry + mtime/size check)
- **Streamlit UI** — drag-and-drop uploads, search results grid, library browser
- **Diverse results** — optional per-source capping so you get variety across files
- **ChromaDB** — persistent vector store with cosine similarity (HNSW index)

---

## Project Structure

```
video-semantic-search/
├── main.py              # Unified entry point (UI launcher + headless indexer)
├── requirements.txt
├── src/
│   ├── config.py        # All paths & tuning constants
│   ├── registry.py      # SQLite file registry
│   ├── extractor.py     # FFmpeg frame extraction
│   ├── embedder.py      # CLIP model loading & embedding workers
│   ├── indexer.py       # Image & video indexing orchestration
│   ├── search.py        # Vector search & result display
│   └── viewer.py        # Streamlit UI
├── data/
│   ├── images/          # Drop your images here
│   ├── videos/          # Drop your videos here
│   └── frames/          # Auto-generated: extracted video frames
└── index/               # Auto-generated: ChromaDB + SQLite registry
```

---

## Requirements

- Python 3.10+
- [FFmpeg](https://ffmpeg.org/download.html) on your `PATH`
- NVIDIA GPU recommended (CLIP runs on CPU too, just slower)

---

## Installation

```bash
# 1. Clone the repo
git clone https://github.com/your-username/video-semantic-search.git
cd video-semantic-search

# 2. Create & activate a virtual environment
python -m venv clip_env
# Windows:
clip_env\Scripts\activate
# macOS / Linux:
source clip_env/bin/activate

# 3. Install PyTorch (CUDA 12.1 — adjust for your system)
#    See https://pytorch.org/get-started for other builds
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 4. Install CLIP
pip install git+https://github.com/openai/CLIP.git

# 5. Install remaining dependencies
pip install -r requirements.txt
```

---

## Usage

### Launch the visual UI *(recommended)*

```bash
python main.py
# or
python main.py ui
# custom port:
python main.py ui --port 8080
```

Opens **http://localhost:8501** in your browser.

| Tab | What you can do |
|-----|-----------------|
| 🔍 Search | Type a query, adjust result count, filter by image/video, enable diverse mode |
| 📂 Upload & Index | Drag-and-drop files — they are saved and indexed immediately |
| 📊 Library | Browse all indexed files with thumbnails and file stats |

### Headless CLI (index only)

```bash
# Index everything in data/ and run demo queries
python main.py index

# Index only, skip demo queries
python main.py index --no-demo
```

---

## Configuration

All paths and tuning knobs live in **`src/config.py`**:

| Constant | Default | Description |
|----------|---------|-------------|
| `CLIP_MODEL` | `"ViT-B/32"` | CLIP variant (heavier models = better accuracy) |
| `FRAMES_PER_SEC` | `1` | Frames extracted per second of video |
| `IMAGE_WORKERS` | `cpu_count // 2` | Parallel workers for image embedding |
| `EMBED_WORKERS` | `cpu_count - 1` | Parallel workers for video frame embedding |
| `CHROMA_BATCH_SIZE` | `200` | Vectors written per ChromaDB batch |

---

## How It Works

```
Upload / drop files
        │
        ▼
  FFmpeg extracts frames (videos)
        │
        ▼
  CLIP encodes each image / frame → 512-dim embedding
        │
        ▼
  ChromaDB stores vectors  ←→  SQLite registry tracks processed files
        │
        ▼
  Query → CLIP encodes text → cosine similarity search → ranked results
```

---

## License

MIT
