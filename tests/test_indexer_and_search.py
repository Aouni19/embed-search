"""Integration tests for incremental indexing and semantic search."""

from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile
import unittest
from typing import Sequence

import numpy as np

from embed_search.indexer import IndexBuilder
from embed_search.searcher import SearchEngine


class DeterministicBowEmbedder:
    """Fast deterministic bag-of-words embedder for hermetic unit/integration tests."""

    def __init__(self, dim: int = 128, model_name: str = "mock-embedder") -> None:
        self._dim = dim
        self._model_name = model_name
        self.encode_doc_calls = 0

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def embedding_dim(self) -> int:
        return self._dim

    @property
    def device(self) -> str:
        return "cpu"

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        for token in text.lower().split():
            cleaned = "".join(ch for ch in token if ch.isalnum())
            if not cleaned:
                continue
            digest = int(hashlib.md5(cleaned.encode("utf-8")).hexdigest(), 16)
            vec[digest % self._dim] += 1.0
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def encode_documents(
        self,
        texts: Sequence[str],
        titles: Sequence[str | None] | None = None,
        batch_size: int = 8,
        show_progress: bool = False,
    ) -> np.ndarray:
        self.encode_doc_calls += 1
        combined = [
            f"{title or ''} {text}"
            for title, text in zip(titles or [None] * len(texts), texts)
        ]
        return np.vstack([self._embed_one(t) for t in combined]).astype(np.float32)

    def encode_query(self, query: str, task: str = "search") -> np.ndarray:
        return self._embed_one(query)


class TestIndexAndSearch(unittest.TestCase):
    def test_build_incremental_dedupe_prune_and_search(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            docs_dir = Path(tmp) / "docs"
            index_dir = Path(tmp) / "index"
            docs_dir.mkdir()

            ml_doc = docs_dir / "ml_notes.md"
            ml_doc.write_text(
                "Gradient descent optimizes neural network weights using backpropagation and regularization.",
                encoding="utf-8",
            )
            # Identical duplicate file should be skipped when dedupe_content=True.
            ml_dupe = docs_dir / "ml_notes_copy.md"
            ml_dupe.write_text(ml_doc.read_text(encoding="utf-8"), encoding="utf-8")

            rust_doc = docs_dir / "rust_intro.txt"
            rust_doc.write_text(
                "Rust ownership and borrow checker prevent data races and memory safety bugs.",
                encoding="utf-8",
            )

            embedder = DeterministicBowEmbedder(dim=128)
            builder = IndexBuilder(embedder, index_dir, dedupe_content=True)

            # 1. Initial build
            first = builder.build([docs_dir])
            self.assertEqual(first.total_files, 2)
            self.assertEqual(first.embedded_chunks, 2)
            self.assertEqual(first.reused_chunks, 0)
            self.assertEqual(len(first.duplicate_files_skipped), 1)
            self.assertEqual(embedder.encode_doc_calls, 1)

            # 2. Second build with no changes -> 0 new embeddings!
            second = builder.build([docs_dir])
            self.assertEqual(second.reused_files, 2)
            self.assertEqual(second.updated_files, 0)
            self.assertEqual(second.embedded_chunks, 0)
            self.assertEqual(embedder.encode_doc_calls, 1)

            # 3. Modify one file & remove duplicate & add a new file -> incremental update
            ml_dupe.unlink()
            python_doc = docs_dir / "python_tips.md"
            python_doc.write_text(
                "Python dataclasses and type annotations make maintainable command line tools.",
                encoding="utf-8",
            )
            third = builder.build([docs_dir])
            self.assertEqual(third.reused_files, 2)
            self.assertEqual(third.updated_files, 1)
            self.assertEqual(third.total_files, 3)
            self.assertEqual(embedder.encode_doc_calls, 2)

            # 4. Delete a file -> pruned from index
            rust_doc.unlink()
            fourth = builder.build([docs_dir])
            self.assertEqual(fourth.pruned_files, 1)
            self.assertEqual(fourth.total_files, 2)

            # 5. Search & filters
            with SearchEngine(index_dir, embedder=embedder) as engine:
                hits = engine.search("neural network gradient descent", top_k=3)
                self.assertGreaterEqual(len(hits), 1)
                self.assertTrue(hits[0].file_path.endswith("ml_notes.md"))

                md_only = engine.search("python dataclasses", top_k=3, file_types=["md"])
                self.assertTrue(all(h.file_type == "md" for h in md_only))

                filtered_path = engine.search("python dataclasses", path_contains="python_tips")
                self.assertEqual(len(filtered_path), 1)

                stats = engine.stats()
                self.assertEqual(stats["unique_files"], 2)
                self.assertEqual(stats["embedding_dimension"], 128)


if __name__ == "__main__":
    unittest.main()
