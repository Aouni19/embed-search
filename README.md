# embed-search

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Model: EmbeddingGemma 2](https://img.shields.io/badge/model-EmbeddingGemma%202-orange.svg)](https://huggingface.co/google/embeddinggemma-2)

A **private, local-first semantic search engine** for your PDFs, Markdown notes, plain text files, and source code—powered by Google DeepMind's [**EmbeddingGemma 2**](https://huggingface.co/google/embeddinggemma-2), NumPy, and SQLite.

No cloud APIs, no external vector database servers, and no data leaves your machine.

---

## What It Does

`embed-search` crawls local directories, extracts and chunks your documents, embeds them into dense normalized vectors on your local GPU/Apple Silicon/CPU, and stores a compact portable index (`vectors.npy` + `metadata.sqlite` + `manifest.json`). You can then search across your entire knowledge base by **meaning** rather than exact keywords—including across **100+ languages**.

### Key Features

- **100% Local & Portable Storage** — Stores embeddings in a contiguous `float32` NumPy matrix alongside a SQLite metadata database. Zero background daemons or Docker containers.
- **Fast Incremental Indexing** — Tracks every file's `mtime` and SHA-256 hash so unchanged files are reused without re-embedding, deleted files are pruned automatically, and writes are committed atomically.
- **Content Deduplication** — Automatically skips duplicate copies of identical files (same SHA-256 digest) during indexing, and supports `--unique-files` per-file grouping at query time.
- **Selective 270M Text-Only Loading** — EmbeddingGemma 2 is natively multimodal (740M parameters total), so `embed-search` disables unused vision and audio encoders by default (`270M` active params) for ~3x faster startup and dramatically lower memory usage.
- **Matryoshka Representation Learning (MRL)** — Truncate embeddings natively to `512d`, `256d`, or `128d` (`--dim 256`) for up to **6x smaller** indexes with minimal retrieval quality loss.
- **Task-Steered Retrieval & Document Titles** — Uses EmbeddingGemma 2's native instruction prefixes (`title: <name> | text: <chunk>` for documents and `search`, `qa`, `code`, `fact`, or `similarity` prompts for queries).
- **Paragraph-Aware Chunking with Noise Filtering** — Preserves paragraph boundaries with configurable sliding-window word overlap while automatically dropping tiny PDF noise artifacts (like isolated page numbers).
- **Warm Interactive Shell & Scriptable JSON Mode** — Run single CLI queries, pipe `--json` output into scripts/RAG pipelines, or keep the model hot in memory with `embed-search interactive`.
- **Automatic Hardware Acceleration** — Automatically picks `CUDA` → Apple Silicon `MPS` → `CPU` with numerically safe `bfloat16`/`float32` precision (avoiding `float16` overflow issues).

---

## Architecture

```mermaid
flowchart LR
    A["Local Folders\n(PDF, MD, TXT, Code)"] --> B["Crawler & Extractor\n(SHA-256 + mtime + Dedupe)"]
    B --> C["Paragraph-Aware Chunker\n(Overlap + Noise Filter)"]
    C --> D["EmbeddingGemma 2\n(270M Text Backbone + MRL)"]
    D --> E["Atomic Local Index\nvectors.npy + metadata.sqlite + manifest.json"]
    Q["Natural-Language Query\n(100+ Languages)"] --> D
    E --> F["Exact Cosine Similarity\n(Dot Product on L2 Vectors)"]
    D --> F
    F --> G["Ranked Results\n(CLI / Interactive / JSON / Python API)"]
```

---

## Installation

### Prerequisites

- Python **3.10+**
- `sentence-transformers>=6.1.0` and `transformers>=5.0.0` (required by EmbeddingGemma 2)

### Install from Source

```bash
git clone https://github.com/Aouni19/embed-search.git
cd embed-search

# Using uv (recommended)
uv venv
source .venv/bin/activate
uv pip install -e .

# Or using standard pip
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

### Model Setup

By default, `embed-search` resolves the embedding model in this order:

1. `--model <path-or-hf-id>` CLI flag
2. `EMBED_SEARCH_MODEL` environment variable
3. Local `./models/embeddinggemma-2` directory (for fully offline use)
4. Hugging Face Hub (`google/embeddinggemma-2`, downloaded automatically on first run)

To download the model locally ahead of time for offline usage:

```bash
huggingface-cli download google/embeddinggemma-2 --local-dir ./models/embeddinggemma-2
```

Verify your environment, hardware acceleration, and model inference:

```bash
embed-search doctor
```

---

## Quick Start

### 1. Index Your Documents

```bash
# Index one or more directories (PDFs, Markdown, plain text)
embed-search index ~/Documents ~/Notes

# Include source code files and use compact 256d Matryoshka vectors
embed-search index ~/Projects ~/Notes --include-code --dim 256 --index ./my-index
```

Running `embed-search index` again on the same directories performs an **incremental update**: unchanged files reuse their existing vectors, modified/new files are embedded, and deleted files are pruned.

### 2. Search Semantically

```bash
# Basic natural-language query
embed-search search "how does regularization affect decision boundaries"

# Return top 10 unique files, filtered to PDFs with score >= 0.60
embed-search search "adversarial audio perturbations" --top-k 10 --type pdf --min-score 0.60 --unique-files

# Use EmbeddingGemma's code retrieval or QA task prompt
embed-search search "incremental sqlite upsert" --task code
embed-search search "what are the core design goals?" --task qa

# Machine-readable JSON output for scripts or RAG pipelines
embed-search search "vector quantization" --json
```

### 3. Interactive Search Shell

Avoid reloading the model between queries by opening a warm REPL session:

```bash
embed-search interactive --index ./index --unique-files
```

Inside the interactive shell, you can adjust search parameters on the fly:

| Command | Action |
| :--- | :--- |
| `/k <N>` | Change number of returned results |
| `/unique` | Toggle one-hit-per-file deduplication |
| `/type pdf,md` | Filter by file extension (`/type all` to reset) |
| `/task <name>` | Switch task prompt (`search`, `qa`, `code`, `fact`, `similarity`) |
| `/quit` | Exit interactive mode |

### 4. Inspect Index Health

```bash
embed-search status --index ./index
```

Displays vector matrix shape, total files, chunk counts by file type, disk footprint, skipped duplicates, and any scanned/image-only or corrupted PDFs detected during crawling.

---

## CLI Reference

You can invoke the tool as `embed-search <command>` or `python -m embed_search <command>`.

| Command | Description |
| :--- | :--- |
| `embed-search index PATH [PATH...]` | Build or incrementally update a local vector index |
| `embed-search search QUERY` | Run a semantic similarity query against an index |
| `embed-search interactive` | Launch a warm interactive search shell |
| `embed-search status` | Inspect index stats, disk size, and PDF diagnostics |
| `embed-search doctor` | Verify Python, PyTorch, device acceleration, and model inference |

### Key `index` Options

| Option | Default | Description |
| :--- | :--- | :--- |
| `--index, -i` | `./index` | Target directory for the index |
| `--model, -m` | Auto-resolved | Local model path or Hugging Face model ID |
| `--dim, -d` | `768` | Matryoshka dimension (`128`, `256`, `512`, `768`) |
| `--device` | `auto` | Compute device (`auto`, `cuda`, `mps`, `cpu`) |
| `--batch-size, -b` | `8` | Embedding batch size |
| `--chunk-words` | `300` | Target words per chunk |
| `--overlap-words` | `40` | Overlapping words carried across chunks |
| `--min-words` / `--min-chars` | `5` / `20` | Filter out tiny noise chunks (set `0` to disable) |
| `--ext` | `.md,.markdown,.txt,.rst` | Comma-separated text file extensions |
| `--include-code` | `false` | Also index source code files (`.py`, `.ts`, `.go`, `.rs`, etc.) |
| `--no-pdf` | `false` | Skip PDF documents |
| `--no-dedupe` | `false` | Keep duplicate files with identical SHA-256 hashes |
| `--rebuild` | `false` | Ignore existing index and re-embed all files from scratch |

### Environment Variables

- `EMBED_SEARCH_MODEL` — Default model path or Hugging Face ID
- `EMBED_SEARCH_INDEX_DIR` — Default index directory

---

## Python API

`embed-search` can also be embedded directly inside Python applications or local RAG workflows:

```python
from embed_search.embedder import EmbeddingGemmaEmbedder
from embed_search.indexer import IndexBuilder
from embed_search.searcher import SearchEngine

embedder = EmbeddingGemmaEmbedder(truncate_dim=256, text_only=True)

builder = IndexBuilder(embedder=embedder, index_dir="./index")
summary = builder.build(["./docs", "./papers"])
print(f"Indexed {summary.total_chunks} chunks from {summary.total_files} files")

with SearchEngine("./index", embedder=embedder) as engine:
    hits = engine.search(
        "How does Matryoshka dimension truncation work?",
        top_k=5,
        unique_files=True,
        task="qa",
    )
    for hit in hits:
        print(f"[{hit.score:.4f}] {hit.file_path} (page={hit.page_number})")
        print(hit.text[:200], "\n")
```

### Multilingual Demo

Try out English, Urdu, and Arabic cross-lingual semantic matching:

```bash
python examples/multilingual_demo.py
```

---

## Index Storage Layout

Each index directory is self-contained and portable:

```text
index/
├── vectors.npy       # L2-normalized float32 matrix of shape (N, D)
├── metadata.sqlite   # Indexed SQLite table mapping chunk_id -> file_path, file_hash, page_number, text, mtime
└── manifest.json     # Model config, dimensions, roots, timestamps, and PDF extraction diagnostics
```

Because vectors are L2-normalized at index and query time, cosine similarity reduces to a single BLAS matrix-vector multiply (`vectors @ query_vector`), delivering sub-millisecond search over tens of thousands of chunks.

---

## Project Structure

```text
embed-search/
├── src/embed_search/
│   ├── __init__.py     # Public package exports
│   ├── __main__.py     # `python -m embed_search` entrypoint
│   ├── chunking.py     # Paragraph-aware overlapping chunker + noise filter
│   ├── cli.py          # Typer + Rich CLI (`index`, `search`, `interactive`, `status`, `doctor`)
│   ├── config.py       # Path/model resolution and hardware device auto-detection
│   ├── crawlers.py     # Text/Markdown/code & PDF extractors with diagnostics
│   ├── embedder.py     # EmbeddingGemma 2 wrapper (MRL, selective loading, task prompts)
│   ├── indexer.py      # Incremental atomic SQLite + NumPy index builder
│   └── searcher.py     # Exact cosine vector search engine with metadata filtering
├── examples/
│   └── multilingual_demo.py
├── tests/
│   ├── test_chunking.py
│   ├── test_cli.py
│   ├── test_crawlers.py
│   └── test_indexer_and_search.py
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

---

## Running Tests

The test suite uses a fast deterministic embedder so unit and integration tests run hermetically without needing GPU hardware or model weights:

```bash
python -m unittest discover -s tests -v
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.

Powered by [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) (Apache 2.0) by Google DeepMind.
