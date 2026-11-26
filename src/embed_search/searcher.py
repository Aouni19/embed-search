"""Semantic vector search engine over a local NumPy + SQLite index."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sqlite3
from typing import Iterable

import numpy as np

from embed_search.embedder import EmbedderProtocol, EmbeddingGemmaEmbedder
from embed_search.indexer import (
    DATABASE_FILENAME,
    MANIFEST_FILENAME,
    VECTORS_FILENAME,
)


@dataclass(slots=True)
class SearchResult:
    """Single ranked search hit."""

    rank: int
    score: float
    file_path: str
    file_type: str
    page_number: int | None
    chunk_index: int
    text: str
    chunk_id: int

    def to_dict(self) -> dict:
        return asdict(self)


class SearchEngine:
    """Load an on-disk vector index and execute semantic queries."""

    def __init__(
        self,
        index_dir: str | Path,
        embedder: EmbedderProtocol | None = None,
        *,
        model: str | Path | None = None,
        device: str | None = None,
        text_only: bool = True,
    ) -> None:
        self.index_dir = Path(index_dir).expanduser().resolve()
        self.vectors_path = self.index_dir / VECTORS_FILENAME
        self.database_path = self.index_dir / DATABASE_FILENAME
        self.manifest_path = self.index_dir / MANIFEST_FILENAME

        if not self.vectors_path.exists():
            raise FileNotFoundError(
                f"Vectors file not found: {self.vectors_path}. Run 'embed-search index' first."
            )
        if not self.database_path.exists():
            raise FileNotFoundError(
                f"Metadata database not found: {self.database_path}. Run 'embed-search index' first."
            )

        self.manifest: dict = (
            json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if self.manifest_path.exists()
            else {}
        )
        self.vectors = np.asarray(np.load(self.vectors_path), dtype=np.float32)
        if self.vectors.ndim != 2:
            raise ValueError(
                f"Expected 2D vector matrix, got shape {self.vectors.shape}"
            )

        self.embedding_dim = int(self.vectors.shape[1])
        self._embedder = embedder
        self._requested_model = model
        self._requested_device = device
        self._text_only = text_only

        self._conn = sqlite3.connect(self.database_path)
        cols = {
            row[1]
            for row in self._conn.execute("PRAGMA table_info(chunks)").fetchall()
        }
        self._has_file_type = "file_type" in cols

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> SearchEngine:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    @property
    def embedder(self) -> EmbedderProtocol:
        if self._embedder is None:
            model_arg = self._requested_model or self.manifest.get("model")
            truncate_dim = self.embedding_dim if self.embedding_dim != 768 else None
            self._embedder = EmbeddingGemmaEmbedder(
                model=model_arg,
                device=self._requested_device,
                truncate_dim=truncate_dim,
                text_only=self._text_only,
            )
        return self._embedder

    def _fetch_chunk(self, chunk_id: int) -> tuple[str, str, int | None, int, str] | None:
        assert self._conn is not None
        if self._has_file_type:
            row = self._conn.execute(
                """
                SELECT file_path, file_type, page_number, chunk_index, text
                FROM chunks
                WHERE chunk_id = ?
                """,
                (chunk_id,),
            ).fetchone()
            return row

        row = self._conn.execute(
            """
            SELECT file_path, page_number, chunk_index, text
            FROM chunks
            WHERE chunk_id = ?
            """,
            (chunk_id,),
        ).fetchone()
        if row is None:
            return None
        file_path, page_number, chunk_index, text = row
        file_type = Path(file_path).suffix.lower().lstrip(".") or "txt"
        return (file_path, file_type, page_number, chunk_index, text)

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        min_score: float | None = None,
        file_types: Iterable[str] | None = None,
        path_contains: str | None = None,
        unique_files: bool = False,
        task: str = "search",
    ) -> list[SearchResult]:
        """Run a semantic query against the index."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Search query cannot be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0.")
        if len(self.vectors) == 0:
            return []

        query_vec = self.embedder.encode_query(cleaned_query, task=task)
        if query_vec.shape[0] != self.embedding_dim:
            raise ValueError(
                f"Query embedding dimension ({query_vec.shape[0]}) does not match "
                f"index dimension ({self.embedding_dim})."
            )

        # Both document and query embeddings are L2-normalized, so dot product == cosine similarity.
        scores = self.vectors @ query_vec
        ranked_indices = np.argsort(scores)[::-1]

        allowed_types = (
            {ft.lower().lstrip(".") for ft in file_types if ft.strip()}
            if file_types
            else None
        )
        path_needle = path_contains.lower() if path_contains else None

        results: list[SearchResult] = []
        seen_files: set[str] = set()

        for raw_idx in ranked_indices:
            chunk_id = int(raw_idx)
            score = float(scores[chunk_id])

            if min_score is not None and score < min_score:
                break

            row = self._fetch_chunk(chunk_id)
            if row is None:
                continue

            file_path, file_type, page_number, chunk_index, text = row

            if allowed_types and file_type.lower() not in allowed_types:
                continue
            if path_needle and path_needle not in file_path.lower():
                continue
            if unique_files:
                if file_path in seen_files:
                    continue
                seen_files.add(file_path)

            results.append(
                SearchResult(
                    rank=len(results) + 1,
                    score=score,
                    file_path=file_path,
                    file_type=file_type,
                    page_number=page_number,
                    chunk_index=chunk_index,
                    text=text,
                    chunk_id=chunk_id,
                )
            )
            if len(results) >= top_k:
                break

        return results

    def stats(self) -> dict:
        """Return diagnostic statistics for the loaded index."""
        assert self._conn is not None
        total_chunks = int(
            self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        )
        unique_files = int(
            self._conn.execute(
                "SELECT COUNT(DISTINCT file_path) FROM chunks"
            ).fetchone()[0]
        )

        by_type: dict[str, int] = {}
        if self._has_file_type:
            for file_type, count in self._conn.execute(
                "SELECT file_type, COUNT(*) FROM chunks GROUP BY file_type ORDER BY COUNT(*) DESC"
            ).fetchall():
                by_type[str(file_type)] = int(count)
        else:
            for (file_path,) in self._conn.execute("SELECT file_path FROM chunks").fetchall():
                ext = Path(file_path).suffix.lower().lstrip(".") or "txt"
                by_type[ext] = by_type.get(ext, 0) + 1

        disk_bytes = sum(
            p.stat().st_size
            for p in (self.vectors_path, self.database_path, self.manifest_path)
            if p.exists()
        )

        return {
            "index_dir": str(self.index_dir),
            "model": self.manifest.get("model", "unknown"),
            "embedding_dimension": self.embedding_dim,
            "vector_shape": list(self.vectors.shape),
            "total_chunks": total_chunks,
            "unique_files": unique_files,
            "chunks_by_type": by_type,
            "disk_bytes": disk_bytes,
            "updated_at": self.manifest.get("updated_at"),
            "roots": self.manifest.get("roots", []),
            "scanned_pdfs": self.manifest.get("scanned_pdfs", []),
            "failed_pdfs": self.manifest.get("failed_pdfs", []),
            "imperfect_pdfs": self.manifest.get("imperfect_pdfs", []),
            "duplicate_files_skipped": self.manifest.get("duplicate_files_skipped", []),
        }
