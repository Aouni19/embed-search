"""CLI smoke tests using Typer's CliRunner."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from typer.testing import CliRunner

from embed_search import __version__
from embed_search.cli import app
from embed_search.indexer import IndexBuilder
from tests.test_indexer_and_search import DeterministicBowEmbedder

runner = CliRunner()


class TestCLI(unittest.TestCase):
    def test_version_flag(self) -> None:
        result = runner.invoke(app, ["--version"])
        self.assertEqual(result.exit_code, 0)
        self.assertIn(__version__, result.stdout)

    def test_status_json_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            docs_dir = Path(tmp) / "docs"
            index_dir = Path(tmp) / "index"
            docs_dir.mkdir()
            (docs_dir / "note.md").write_text(
                "Local vector indexes store normalized embeddings alongside SQLite metadata.",
                encoding="utf-8",
            )

            embedder = DeterministicBowEmbedder(dim=128)
            IndexBuilder(embedder, index_dir).build([docs_dir])

            result = runner.invoke(app, ["status", "--index", str(index_dir), "--json"])
            self.assertEqual(result.exit_code, 0)
            payload = json.loads(result.stdout)
            self.assertEqual(payload["total_chunks"], 1)
            self.assertEqual(payload["embedding_dimension"], 128)

    def test_status_missing_index_exits_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = runner.invoke(app, ["status", "--index", str(Path(tmp) / "missing")])
            self.assertNotEqual(result.exit_code, 0)


if __name__ == "__main__":
    unittest.main()
