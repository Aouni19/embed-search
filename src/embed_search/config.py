"""Configuration, path resolution, and hardware device detection."""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_MODEL_ID = "google/embeddinggemma-2"
LOCAL_MODEL_SUBPATH = Path("models") / "embeddinggemma-2"

VALID_MRL_DIMS: tuple[int, ...] = (128, 256, 512, 768)

VALID_TASKS: dict[str, str] = {
    "search": "SearchQuery",
    "qa": "QuestionAnswering",
    "code": "CodeRetrieval",
    "fact": "FactChecking",
    "similarity": "SentenceSimilarity",
}

DEFAULT_TEXT_EXTENSIONS: frozenset[str] = frozenset({
    ".md",
    ".markdown",
    ".txt",
    ".rst",
})

CODE_EXTENSIONS: frozenset[str] = frozenset({
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".java",
    ".kt",
    ".go",
    ".rs",
    ".c",
    ".cpp",
    ".h",
    ".hpp",
    ".sh",
    ".sql",
    ".yaml",
    ".yml",
    ".toml",
    ".json",
})

DEFAULT_SKIP_DIRS: frozenset[str] = frozenset({
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    "build",
    "dist",
    ".cache",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    "target",
})


def resolve_model_path(model: str | Path | None = None) -> str:
    """Resolve model path or Hugging Face Hub ID.

    Priority:
    1. Explicit ``model`` argument
    2. ``EMBED_SEARCH_MODEL`` environment variable
    3. Local ``./models/embeddinggemma-2`` (cwd or package repo root)
    4. Hugging Face Hub ID ``google/embeddinggemma-2``
    """
    if model is not None:
        candidate = Path(model).expanduser()
        return str(candidate.resolve()) if candidate.exists() else str(model)

    env_model = os.environ.get("EMBED_SEARCH_MODEL")
    if env_model:
        candidate = Path(env_model).expanduser()
        return str(candidate.resolve()) if candidate.exists() else env_model

    cwd_local = Path.cwd() / LOCAL_MODEL_SUBPATH
    if cwd_local.is_dir():
        return str(cwd_local.resolve())

    repo_root_local = Path(__file__).resolve().parents[2] / LOCAL_MODEL_SUBPATH
    if repo_root_local.is_dir():
        return str(repo_root_local.resolve())

    return DEFAULT_MODEL_ID


def resolve_index_dir(index_dir: str | Path | None = None) -> Path:
    """Resolve the index directory path."""
    if index_dir is not None:
        return Path(index_dir).expanduser().resolve()

    env_dir = os.environ.get("EMBED_SEARCH_INDEX_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()

    return (Path.cwd() / "index").resolve()


def detect_device(requested: str | None = None) -> str:
    """Detect the best available compute device (cuda > mps > cpu)."""
    if requested and requested.lower() != "auto":
        return requested.lower()

    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return "mps"
    except Exception:
        pass

    return "cpu"
