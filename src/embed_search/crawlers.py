"""File discovery and text/PDF extraction crawlers."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import logging
from pathlib import Path
from typing import Iterable, Sequence

from pypdf import PdfReader

from embed_search.chunking import (
    DEFAULT_MIN_CHARS,
    DEFAULT_MIN_WORDS,
    DEFAULT_OVERLAP_WORDS,
    DEFAULT_TARGET_WORDS,
    chunk_text,
)
from embed_search.config import DEFAULT_SKIP_DIRS, DEFAULT_TEXT_EXTENSIONS

# Keep pypdf's noisy font/layout warnings out of CLI output.
logging.getLogger("pypdf").setLevel(logging.ERROR)


@dataclass(slots=True)
class ChunkRecord:
    """Normalized text chunk extracted from a local file."""

    file_path: str
    file_hash: str
    file_type: str
    page_number: int | None
    chunk_index: int
    text: str
    mtime: float


@dataclass(slots=True)
class CrawlStats:
    """Diagnostics collected while crawling and extracting documents."""

    scanned_pdfs: list[str] = field(default_factory=list)
    failed_pdfs: list[str] = field(default_factory=list)
    imperfect_pdfs: list[str] = field(default_factory=list)
    failed_text_files: list[str] = field(default_factory=list)


def compute_file_hash(path: Path, block_size: int = 1024 * 1024) -> str:
    """Compute the SHA-256 hex digest of a file."""
    sha256 = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(block_size):
            sha256.update(chunk)
    return sha256.hexdigest()


def should_skip_relative(
    rel_path: Path,
    skip_dirs: Iterable[str] = DEFAULT_SKIP_DIRS,
) -> bool:
    """Return True if a path relative to its scan root should be skipped."""
    skip_set = set(skip_dirs)
    parts = rel_path.parts
    if any(part.startswith(".") for part in parts):
        return True
    if any(part in skip_set for part in parts[:-1]):
        return True
    return rel_path.name.startswith("~$")


def discover_files(
    roots: Sequence[str | Path],
    extensions: Iterable[str] = DEFAULT_TEXT_EXTENSIONS,
    include_pdfs: bool = True,
    skip_dirs: Iterable[str] = DEFAULT_SKIP_DIRS,
) -> list[Path]:
    """Discover unique indexable files under one or more root paths.

    Roots may be directories or individual files. Overlapping roots are
    deduplicated by resolved path.
    """
    allowed_exts = {
        ext.lower() if ext.startswith(".") else f".{ext.lower()}"
        for ext in extensions
    }
    if include_pdfs:
        allowed_exts.add(".pdf")

    discovered: list[Path] = []
    seen_resolved: set[str] = set()

    for raw_root in roots:
        scan_root = Path(raw_root).expanduser()
        if not scan_root.exists():
            logging.warning("Path does not exist; skipping: %s", scan_root)
            continue

        if scan_root.is_file():
            if scan_root.suffix.lower() in allowed_exts and not scan_root.name.startswith("~$"):
                resolved = str(scan_root.resolve())
                if resolved not in seen_resolved:
                    seen_resolved.add(resolved)
                    discovered.append(scan_root.resolve())
            continue

        if not scan_root.is_dir():
            continue

        for path in sorted(scan_root.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(scan_root)
            if should_skip_relative(rel, skip_dirs=skip_dirs):
                continue
            if path.suffix.lower() not in allowed_exts:
                continue

            resolved = str(path.resolve())
            if resolved in seen_resolved:
                continue
            seen_resolved.add(resolved)
            discovered.append(path.resolve())

    return discovered


def extract_text_file(
    path: Path,
    file_hash: str,
    mtime: float,
    target_words: int = DEFAULT_TARGET_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
    min_words: int = DEFAULT_MIN_WORDS,
    min_chars: int = DEFAULT_MIN_CHARS,
) -> tuple[list[ChunkRecord], bool]:
    """Extract chunks from a plain-text, Markdown, or source code file.

    Returns:
        (chunks, had_error)
    """
    try:
        content = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return [], True

    file_type = path.suffix.lower().lstrip(".") or "txt"
    text_chunks = chunk_text(
        content,
        target_words=target_words,
        overlap_words=overlap_words,
        min_words=min_words,
        min_chars=min_chars,
    )
    records = [
        ChunkRecord(
            file_path=str(path),
            file_hash=file_hash,
            file_type=file_type,
            page_number=None,
            chunk_index=idx,
            text=chunk,
            mtime=mtime,
        )
        for idx, chunk in enumerate(text_chunks)
    ]
    return records, False


def extract_pdf_file(
    path: Path,
    file_hash: str,
    mtime: float,
    target_words: int = DEFAULT_TARGET_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
    min_words: int = DEFAULT_MIN_WORDS,
    min_chars: int = DEFAULT_MIN_CHARS,
) -> tuple[list[ChunkRecord], bool]:
    """Extract chunks page-by-page from a PDF document.

    Returns:
        (chunks, had_extraction_error)
    """
    chunks: list[ChunkRecord] = []
    had_extraction_error = False

    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception:
                return [], True
            if reader.is_encrypted:
                return [], True
        pages = reader.pages
    except Exception:
        return [], True

    for page_number, page in enumerate(pages, start=1):
        try:
            text = (page.extract_text() or "").strip()
        except Exception:
            had_extraction_error = True
            continue

        if not text:
            continue

        page_chunks = chunk_text(
            text,
            target_words=target_words,
            overlap_words=overlap_words,
            min_words=min_words,
            min_chars=min_chars,
        )
        for chunk_index, chunk in enumerate(page_chunks):
            chunks.append(
                ChunkRecord(
                    file_path=str(path),
                    file_hash=file_hash,
                    file_type="pdf",
                    page_number=page_number,
                    chunk_index=chunk_index,
                    text=chunk,
                    mtime=mtime,
                )
            )

    return chunks, had_extraction_error


def extract_file(
    path: Path,
    file_hash: str,
    mtime: float,
    stats: CrawlStats,
    target_words: int = DEFAULT_TARGET_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
    min_words: int = DEFAULT_MIN_WORDS,
    min_chars: int = DEFAULT_MIN_CHARS,
) -> list[ChunkRecord]:
    """Extract chunks from either a PDF or text-based file and update diagnostics."""
    if path.suffix.lower() == ".pdf":
        chunks, had_error = extract_pdf_file(
            path,
            file_hash=file_hash,
            mtime=mtime,
            target_words=target_words,
            overlap_words=overlap_words,
            min_words=min_words,
            min_chars=min_chars,
        )
        if not chunks:
            if had_error:
                stats.failed_pdfs.append(str(path))
            else:
                stats.scanned_pdfs.append(str(path))
            return []
        if had_error:
            stats.imperfect_pdfs.append(str(path))
        return chunks

    chunks, had_error = extract_text_file(
        path,
        file_hash=file_hash,
        mtime=mtime,
        target_words=target_words,
        overlap_words=overlap_words,
        min_words=min_words,
        min_chars=min_chars,
    )
    if had_error:
        stats.failed_text_files.append(str(path))
        return []
    return chunks
