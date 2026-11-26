"""Incremental vector + SQLite index builder."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
from typing import Iterable, Sequence

import numpy as np

from embed_search.chunking import (
    DEFAULT_MIN_CHARS,
    DEFAULT_MIN_WORDS,
    DEFAULT_OVERLAP_WORDS,
    DEFAULT_TARGET_WORDS,
)
from embed_search.config import DEFAULT_SKIP_DIRS, DEFAULT_TEXT_EXTENSIONS
from embed_search.crawlers import (
    ChunkRecord,
    CrawlStats,
    compute_file_hash,
    discover_files,
    extract_file,
)
from embed_search.embedder import EmbedderProtocol

INDEX_SCHEMA_VERSION = 2

VECTORS_FILENAME = "vectors.npy"
DATABASE_FILENAME = "metadata.sqlite"
MANIFEST_FILENAME = "manifest.json"


@dataclass(slots=True)
class IndexBuildResult:
    """Summary returned after building or incrementally updating an index."""

    index_dir: Path
    model: str
    embedding_dimension: int
    total_chunks: int
    total_files: int
    reused_chunks: int
    embedded_chunks: int
    reused_files: int
    updated_files: int
    pruned_files: int
    duplicate_files_skipped: list[str] = field(default_factory=list)
    scanned_pdfs: list[str] = field(default_factory=list)
    failed_pdfs: list[str] = field(default_factory=list)
    imperfect_pdfs: list[str] = field(default_factory=list)
    failed_text_files: list[str] = field(default_factory=list)


def _load_existing_index(
    index_dir: Path,
) -> tuple[dict[str, tuple[list[ChunkRecord], np.ndarray]], dict | None]:
    """Load an existing index grouped by file_path for incremental reuse."""
    vectors_path = index_dir / VECTORS_FILENAME
    db_path = index_dir / DATABASE_FILENAME
    manifest_path = index_dir / MANIFEST_FILENAME

    if not (vectors_path.exists() and db_path.exists() and manifest_path.exists()):
        return {}, None

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        vectors = np.load(vectors_path)
    except Exception:
        return {}, None

    grouped_records: dict[str, list[ChunkRecord]] = {}
    grouped_ids: dict[str, list[int]] = {}

    conn = sqlite3.connect(db_path)
    try:
        columns = {
            row[1] for row in conn.execute("PRAGMA table_info(chunks)").fetchall()
        }
        has_file_type = "file_type" in columns
        if has_file_type:
            rows = conn.execute(
                """
                SELECT chunk_id, file_path, file_hash, file_type,
                       page_number, chunk_index, text, mtime
                FROM chunks
                ORDER BY chunk_id ASC
                """
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT chunk_id, file_path, file_hash,
                       page_number, chunk_index, text, mtime
                FROM chunks
                ORDER BY chunk_id ASC
                """
            ).fetchall()
    except sqlite3.Error:
        conn.close()
        return {}, None
    conn.close()

    if len(rows) != len(vectors):
        return {}, None

    for row in rows:
        if has_file_type:
            chunk_id, file_path, file_hash, file_type, page_number, chunk_index, text, mtime = row
        else:
            chunk_id, file_path, file_hash, page_number, chunk_index, text, mtime = row
            file_type = Path(file_path).suffix.lower().lstrip(".") or "txt"

        record = ChunkRecord(
            file_path=file_path,
            file_hash=file_hash,
            file_type=file_type,
            page_number=page_number,
            chunk_index=chunk_index,
            text=text,
            mtime=float(mtime),
        )
        grouped_records.setdefault(file_path, []).append(record)
        grouped_ids.setdefault(file_path, []).append(int(chunk_id))

    existing: dict[str, tuple[list[ChunkRecord], np.ndarray]] = {}
    for file_path, records in grouped_records.items():
        ids = grouped_ids[file_path]
        existing[file_path] = (records, np.asarray(vectors[ids], dtype=np.float32))

    return existing, manifest


def _is_incremental_compatible(
    manifest: dict | None,
    *,
    model_name: str,
    embedding_dim: int,
    target_words: int,
    overlap_words: int,
    min_words: int,
    min_chars: int,
) -> bool:
    """Return True if an existing index can safely be reused incrementally."""
    if not manifest:
        return False
    if manifest.get("model") != model_name:
        return False
    if int(manifest.get("embedding_dimension", -1)) != embedding_dim:
        return False
    if manifest.get("target_words", DEFAULT_TARGET_WORDS) != target_words:
        return False
    if manifest.get("overlap_words", DEFAULT_OVERLAP_WORDS) != overlap_words:
        return False
    if manifest.get("min_words", DEFAULT_MIN_WORDS) != min_words:
        return False
    if manifest.get("min_chars", DEFAULT_MIN_CHARS) != min_chars:
        return False
    return True


def _write_index_atomically(
    index_dir: Path,
    chunks: list[ChunkRecord],
    vectors: np.ndarray,
    manifest: dict,
) -> None:
    """Persist vectors, SQLite metadata, and manifest safely using temp files."""
    index_dir.mkdir(parents=True, exist_ok=True)

    vectors_path = index_dir / VECTORS_FILENAME
    db_path = index_dir / DATABASE_FILENAME
    manifest_path = index_dir / MANIFEST_FILENAME

    tmp_vectors = index_dir / f".{VECTORS_FILENAME}.tmp"
    tmp_db = index_dir / f".{DATABASE_FILENAME}.tmp"
    tmp_manifest = index_dir / f".{MANIFEST_FILENAME}.tmp"

    # np.save appends ".npy" if the path doesn't end with .npy, so write via file object.
    with tmp_vectors.open("wb") as handle:
        np.save(handle, np.asarray(vectors, dtype=np.float32))

    if tmp_db.exists():
        tmp_db.unlink()

    conn = sqlite3.connect(tmp_db)
    try:
        conn.execute(
            """
            CREATE TABLE chunks (
                chunk_id INTEGER PRIMARY KEY,
                file_path TEXT NOT NULL,
                file_hash TEXT NOT NULL,
                file_type TEXT NOT NULL,
                page_number INTEGER,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                mtime REAL NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX idx_chunks_file_path ON chunks(file_path)")
        conn.execute("CREATE INDEX idx_chunks_file_type ON chunks(file_type)")
        conn.execute("CREATE INDEX idx_chunks_file_hash ON chunks(file_hash)")

        conn.executemany(
            """
            INSERT INTO chunks (
                chunk_id, file_path, file_hash, file_type,
                page_number, chunk_index, text, mtime
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                (
                    chunk_id,
                    chunk.file_path,
                    chunk.file_hash,
                    chunk.file_type,
                    chunk.page_number,
                    chunk.chunk_index,
                    chunk.text,
                    chunk.mtime,
                )
                for chunk_id, chunk in enumerate(chunks)
            ),
        )
        conn.commit()
    finally:
        conn.close()

    tmp_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    os.replace(tmp_vectors, vectors_path)
    os.replace(tmp_db, db_path)
    os.replace(tmp_manifest, manifest_path)


class IndexBuilder:
    """Build or incrementally update a local semantic search index."""

    def __init__(
        self,
        embedder: EmbedderProtocol,
        index_dir: str | Path,
        *,
        target_words: int = DEFAULT_TARGET_WORDS,
        overlap_words: int = DEFAULT_OVERLAP_WORDS,
        min_words: int = DEFAULT_MIN_WORDS,
        min_chars: int = DEFAULT_MIN_CHARS,
        batch_size: int = 8,
        dedupe_content: bool = True,
    ) -> None:
        self.embedder = embedder
        self.index_dir = Path(index_dir).expanduser().resolve()
        self.target_words = target_words
        self.overlap_words = overlap_words
        self.min_words = min_words
        self.min_chars = min_chars
        self.batch_size = batch_size
        self.dedupe_content = dedupe_content

    def build(
        self,
        roots: Sequence[str | Path],
        *,
        extensions: Iterable[str] = DEFAULT_TEXT_EXTENSIONS,
        include_pdfs: bool = True,
        skip_dirs: Iterable[str] = DEFAULT_SKIP_DIRS,
        rebuild: bool = False,
        show_progress: bool = False,
    ) -> IndexBuildResult:
        """Scan roots, reuse unchanged embeddings when possible, and persist index."""
        normalized_exts = sorted(
            {
                ext.lower() if ext.startswith(".") else f".{ext.lower()}"
                for ext in extensions
            }
        )
        discovered_files = discover_files(
            roots,
            extensions=normalized_exts,
            include_pdfs=include_pdfs,
            skip_dirs=skip_dirs,
        )

        existing_by_path: dict[str, tuple[list[ChunkRecord], np.ndarray]] = {}
        existing_manifest: dict | None = None
        if not rebuild:
            loaded_existing, loaded_manifest = _load_existing_index(self.index_dir)
            if _is_incremental_compatible(
                loaded_manifest,
                model_name=self.embedder.model_name,
                embedding_dim=self.embedder.embedding_dim,
                target_words=self.target_words,
                overlap_words=self.overlap_words,
                min_words=self.min_words,
                min_chars=self.min_chars,
            ):
                existing_by_path = loaded_existing
                existing_manifest = loaded_manifest

        crawl_stats = CrawlStats()
        duplicate_files_skipped: list[str] = []
        seen_hashes: set[str] = set()

        reused_chunks: list[ChunkRecord] = []
        reused_vector_blocks: list[np.ndarray] = []
        new_chunks: list[ChunkRecord] = []

        reused_files = 0
        updated_files = 0
        discovered_path_strings: set[str] = set()

        for file_path in discovered_files:
            path_str = str(file_path)
            discovered_path_strings.add(path_str)

            try:
                mtime = file_path.stat().st_mtime
            except OSError:
                crawl_stats.failed_text_files.append(path_str)
                continue

            existing_entry = existing_by_path.get(path_str)
            reusable = False
            file_hash: str | None = None

            if existing_entry is not None:
                prev_records, prev_vectors = existing_entry
                if prev_records and abs(prev_records[0].mtime - mtime) < 1e-6:
                    file_hash = prev_records[0].file_hash
                    reusable = True
                else:
                    try:
                        file_hash = compute_file_hash(file_path)
                    except OSError:
                        crawl_stats.failed_text_files.append(path_str)
                        continue
                    if prev_records and prev_records[0].file_hash == file_hash:
                        # Content unchanged even though mtime changed; update mtime in metadata.
                        prev_records = [
                            ChunkRecord(
                                file_path=rec.file_path,
                                file_hash=rec.file_hash,
                                file_type=rec.file_type,
                                page_number=rec.page_number,
                                chunk_index=rec.chunk_index,
                                text=rec.text,
                                mtime=mtime,
                            )
                            for rec in prev_records
                        ]
                        existing_entry = (prev_records, prev_vectors)
                        reusable = True

            if file_hash is None:
                try:
                    file_hash = compute_file_hash(file_path)
                except OSError:
                    crawl_stats.failed_text_files.append(path_str)
                    continue

            if self.dedupe_content and file_hash in seen_hashes:
                duplicate_files_skipped.append(path_str)
                continue
            seen_hashes.add(file_hash)

            if reusable and existing_entry is not None:
                prev_records, prev_vectors = existing_entry
                reused_chunks.extend(prev_records)
                reused_vector_blocks.append(prev_vectors)
                reused_files += 1
                continue

            extracted = extract_file(
                file_path,
                file_hash=file_hash,
                mtime=mtime,
                stats=crawl_stats,
                target_words=self.target_words,
                overlap_words=self.overlap_words,
                min_words=self.min_words,
                min_chars=self.min_chars,
            )
            if extracted:
                new_chunks.extend(extracted)
                updated_files += 1

        pruned_files = len(set(existing_by_path.keys()) - discovered_path_strings)

        if not reused_chunks and not new_chunks:
            raise RuntimeError(
                "No indexable text chunks were found in the specified paths."
            )

        if new_chunks:
            texts = [chunk.text for chunk in new_chunks]
            titles = [Path(chunk.file_path).stem for chunk in new_chunks]
            new_vectors = self.embedder.encode_documents(
                texts,
                titles=titles,
                batch_size=self.batch_size,
                show_progress=show_progress,
            )
        else:
            new_vectors = np.empty(
                (0, self.embedder.embedding_dim), dtype=np.float32
            )

        all_chunks = reused_chunks + new_chunks
        vector_blocks: list[np.ndarray] = list(reused_vector_blocks)
        if len(new_vectors) > 0:
            vector_blocks.append(new_vectors)

        all_vectors = np.vstack(vector_blocks).astype(np.float32, copy=False)
        unique_files = len({chunk.file_path for chunk in all_chunks})
        now_iso = datetime.now(timezone.utc).isoformat()

        manifest = {
            "schema_version": INDEX_SCHEMA_VERSION,
            "created_at": (existing_manifest or {}).get("created_at", now_iso),
            "updated_at": now_iso,
            "model": self.embedder.model_name,
            "embedding_dimension": int(all_vectors.shape[1]),
            "chunk_count": int(all_vectors.shape[0]),
            "file_count": unique_files,
            "roots": [str(Path(root).expanduser().resolve()) for root in roots],
            "extensions": normalized_exts,
            "include_pdfs": include_pdfs,
            "target_words": self.target_words,
            "overlap_words": self.overlap_words,
            "min_words": self.min_words,
            "min_chars": self.min_chars,
            "dedupe_content": self.dedupe_content,
            "reused_chunks": len(reused_chunks),
            "embedded_chunks": len(new_chunks),
            "duplicate_files_skipped": duplicate_files_skipped,
            "scanned_pdfs": crawl_stats.scanned_pdfs,
            "failed_pdfs": crawl_stats.failed_pdfs,
            "imperfect_pdfs": crawl_stats.imperfect_pdfs,
            "failed_text_files": crawl_stats.failed_text_files,
        }

        _write_index_atomically(
            self.index_dir,
            chunks=all_chunks,
            vectors=all_vectors,
            manifest=manifest,
        )

        return IndexBuildResult(
            index_dir=self.index_dir,
            model=self.embedder.model_name,
            embedding_dimension=int(all_vectors.shape[1]),
            total_chunks=len(all_chunks),
            total_files=unique_files,
            reused_chunks=len(reused_chunks),
            embedded_chunks=len(new_chunks),
            reused_files=reused_files,
            updated_files=updated_files,
            pruned_files=pruned_files,
            duplicate_files_skipped=duplicate_files_skipped,
            scanned_pdfs=crawl_stats.scanned_pdfs,
            failed_pdfs=crawl_stats.failed_pdfs,
            imperfect_pdfs=crawl_stats.imperfect_pdfs,
            failed_text_files=crawl_stats.failed_text_files,
        )
