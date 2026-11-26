"""Unit tests for paragraph-aware overlapping text chunking."""

from __future__ import annotations

import unittest

from embed_search.chunking import chunk_text


class TestChunkText(unittest.TestCase):
    def test_empty_and_whitespace_returns_empty(self) -> None:
        self.assertEqual(chunk_text(""), [])
        self.assertEqual(chunk_text("   \n\n\t  "), [])

    def test_filters_tiny_noise_fragments(self) -> None:
        # Simulates isolated Roman numeral page numbers like "i" on PDF cover pages.
        self.assertEqual(chunk_text("i"), [])
        self.assertEqual(chunk_text("Page 1"), [])
        # Disabling filters preserves short strings.
        self.assertEqual(chunk_text("i", min_words=0, min_chars=0), ["i"])

    def test_preserves_short_meaningful_paragraph(self) -> None:
        text = "Semantic search finds relevant passages using dense vector similarity."
        chunks = chunk_text(text, target_words=50, overlap_words=10)
        self.assertEqual(chunks, [text])

    def test_packs_multiple_paragraphs_with_overlap(self) -> None:
        p1 = " ".join(f"alpha{i}" for i in range(15))
        p2 = " ".join(f"beta{i}" for i in range(15))
        p3 = " ".join(f"gamma{i}" for i in range(15))
        text = f"{p1}\n\n{p2}\n\n{p3}"

        chunks = chunk_text(text, target_words=25, overlap_words=5)
        self.assertGreaterEqual(len(chunks), 2)
        # Trailing 5 words of chunk 0 should appear at start of chunk 1.
        tail = chunks[0].split()[-5:]
        head = chunks[1].split()[:5]
        self.assertEqual(tail, head)

    def test_splits_oversized_paragraph_with_sliding_window(self) -> None:
        long_para = " ".join(f"word{i}" for i in range(120))
        chunks = chunk_text(long_para, target_words=50, overlap_words=10)
        self.assertEqual(len(chunks), 3)
        self.assertEqual(len(chunks[0].split()), 50)
        self.assertEqual(chunks[0].split()[-10:], chunks[1].split()[:10])
        self.assertEqual(chunks[1].split()[-10:], chunks[2].split()[:10])

    def test_invalid_parameters_raise(self) -> None:
        with self.assertRaises(ValueError):
            chunk_text("hello world test sentence here", target_words=0)
        with self.assertRaises(ValueError):
            chunk_text("hello world test sentence here", target_words=20, overlap_words=20)
        with self.assertRaises(ValueError):
            chunk_text("hello world test sentence here", target_words=20, overlap_words=-1)


if __name__ == "__main__":
    unittest.main()
