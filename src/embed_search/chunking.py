"""Paragraph-aware text chunking with overlap and noise filtering."""

from __future__ import annotations

import re

DEFAULT_TARGET_WORDS = 300
DEFAULT_OVERLAP_WORDS = 40
DEFAULT_MIN_WORDS = 5
DEFAULT_MIN_CHARS = 20


def _split_large_paragraph(
    words: list[str],
    target_words: int,
    overlap_words: int,
) -> list[list[str]]:
    """Split a single paragraph longer than ``target_words`` using a sliding window."""
    parts: list[list[str]] = []
    step = target_words - overlap_words
    start = 0
    total = len(words)

    while start < total:
        end = min(start + target_words, total)
        parts.append(words[start:end])
        if end == total:
            break
        start += step

    return parts


def _is_meaningful_chunk(text: str, min_words: int, min_chars: int) -> bool:
    """Filter out tiny noise fragments such as isolated page numbers or headers."""
    stripped = text.strip()
    if not stripped:
        return False
    if min_chars > 0 and len(stripped) < min_chars:
        return False
    if min_words > 0 and len(stripped.split()) < min_words:
        return False
    return True


def chunk_text(
    text: str,
    target_words: int = DEFAULT_TARGET_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
    min_words: int = DEFAULT_MIN_WORDS,
    min_chars: int = DEFAULT_MIN_CHARS,
) -> list[str]:
    """Split text into paragraph-aware overlapping word chunks.

    Args:
        text: Input text to split.
        target_words: Approximate maximum words per chunk.
        overlap_words: Number of trailing words carried over to the next chunk.
        min_words: Minimum word count required to keep a chunk (0 disables).
        min_chars: Minimum character count required to keep a chunk (0 disables).

    Returns:
        List of cleaned text chunks.
    """
    if target_words <= 0:
        raise ValueError("target_words must be greater than 0")
    if overlap_words < 0 or overlap_words >= target_words:
        raise ValueError("overlap_words must be >= 0 and < target_words")

    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []

    paragraphs = re.split(r"\n\s*\n", normalized)
    raw_chunks: list[str] = []
    current_words: list[str] = []

    for paragraph in paragraphs:
        words = paragraph.split()
        if not words:
            continue

        if len(words) > target_words:
            if current_words:
                raw_chunks.append(" ".join(current_words))
                current_words = current_words[-overlap_words:] if overlap_words else []

            large_parts = _split_large_paragraph(words, target_words, overlap_words)
            for idx, part in enumerate(large_parts):
                if idx < len(large_parts) - 1:
                    raw_chunks.append(" ".join(part))
                else:
                    current_words = list(part)
            continue

        if current_words and len(current_words) + len(words) > target_words:
            raw_chunks.append(" ".join(current_words))
            current_words = current_words[-overlap_words:] if overlap_words else []

        current_words.extend(words)

    if current_words:
        raw_chunks.append(" ".join(current_words))

    return [
        chunk
        for chunk in raw_chunks
        if _is_meaningful_chunk(chunk, min_words=min_words, min_chars=min_chars)
    ]
