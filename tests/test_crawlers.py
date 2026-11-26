"""Unit tests for file discovery and text/PDF crawlers."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from pypdf import PdfWriter

from embed_search.crawlers import CrawlStats, compute_file_hash, discover_files, extract_file


class TestCrawlers(unittest.TestCase):
    def test_discover_files_handles_hidden_parent_and_skips_relative_hidden(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Scan root itself is inside a dot-prefixed directory; files inside
            # the root should still be discovered (relative path check!).
            root = Path(tmp) / ".workspace" / "docs"
            root.mkdir(parents=True)

            good_md = root / "guide.md"
            good_md.write_text("Semantic search guide with enough words to index.", encoding="utf-8")

            hidden_file = root / ".secret.md"
            hidden_file.write_text("Should not be discovered.", encoding="utf-8")

            skipped_dir = root / "node_modules"
            skipped_dir.mkdir()
            (skipped_dir / "pkg.md").write_text("Ignored dependency docs.", encoding="utf-8")

            temp_office = root / "~$draft.md"
            temp_office.write_text("Temporary lock file.", encoding="utf-8")

            found = discover_files([root, root / "guide.md"])
            self.assertEqual(found, [good_md.resolve()])

    def test_extract_blank_pdf_recorded_as_scanned(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "blank_scan.pdf"
            writer = PdfWriter()
            writer.add_blank_page(width=200, height=200)
            with pdf_path.open("wb") as handle:
                writer.write(handle)

            stats = CrawlStats()
            chunks = extract_file(
                pdf_path,
                file_hash=compute_file_hash(pdf_path),
                mtime=pdf_path.stat().st_mtime,
                stats=stats,
            )
            self.assertEqual(chunks, [])
            self.assertEqual(stats.scanned_pdfs, [str(pdf_path)])
            self.assertEqual(stats.failed_pdfs, [])

    def test_extract_corrupt_pdf_recorded_as_failed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_pdf = Path(tmp) / "corrupt.pdf"
            bad_pdf.write_bytes(b"not a valid pdf header at all")

            stats = CrawlStats()
            chunks = extract_file(
                bad_pdf,
                file_hash=compute_file_hash(bad_pdf),
                mtime=bad_pdf.stat().st_mtime,
                stats=stats,
            )
            self.assertEqual(chunks, [])
            self.assertEqual(stats.failed_pdfs, [str(bad_pdf)])


if __name__ == "__main__":
    unittest.main()
