"""Local semantic search engine powered by EmbeddingGemma 2."""

from embed_search.chunking import chunk_text
from embed_search.config import (
    CODE_EXTENSIONS,
    DEFAULT_MODEL_ID,
    DEFAULT_TEXT_EXTENSIONS,
    VALID_MRL_DIMS,
    VALID_TASKS,
    detect_device,
    resolve_index_dir,
    resolve_model_path,
)
from embed_search.indexer import IndexBuilder, IndexBuildResult
from embed_search.searcher import SearchEngine, SearchResult

__all__ = [
    "__version__",
    "CODE_EXTENSIONS",
    "DEFAULT_MODEL_ID",
    "DEFAULT_TEXT_EXTENSIONS",
    "VALID_MRL_DIMS",
    "VALID_TASKS",
    "IndexBuilder",
    "IndexBuildResult",
    "SearchEngine",
    "SearchResult",
    "chunk_text",
    "detect_device",
    "resolve_index_dir",
    "resolve_model_path",
]

__version__ = "0.1.0"
