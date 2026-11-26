"""Rich Typer CLI for embed-search."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Annotated, Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
import typer

from embed_search import __version__
from embed_search.chunking import (
    DEFAULT_MIN_CHARS,
    DEFAULT_MIN_WORDS,
    DEFAULT_OVERLAP_WORDS,
    DEFAULT_TARGET_WORDS,
)
from embed_search.config import (
    CODE_EXTENSIONS,
    DEFAULT_TEXT_EXTENSIONS,
    VALID_MRL_DIMS,
    VALID_TASKS,
    detect_device,
    resolve_index_dir,
    resolve_model_path,
)
from embed_search.embedder import EmbeddingGemmaEmbedder
from embed_search.indexer import IndexBuilder
from embed_search.searcher import SearchEngine, SearchResult

app = typer.Typer(
    name="embed-search",
    help="Local semantic search engine for PDFs, Markdown, text, and code powered by EmbeddingGemma 2.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()
err_console = Console(stderr=True)


def _format_bytes(num_bytes: int) -> str:
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{num_bytes} B"


def _render_results(
    query: str,
    results: list[SearchResult],
    *,
    full_text: bool = False,
    elapsed_ms: float | None = None,
) -> None:
    subtitle = f"{len(results)} match(es)"
    if elapsed_ms is not None:
        subtitle += f" in {elapsed_ms:.1f} ms"
    console.print()
    console.print(
        Panel(
            Text(query, style="bold cyan"),
            title="Query",
            subtitle=subtitle,
            border_style="cyan",
        )
    )

    if not results:
        console.print("[yellow]No matching chunks found.[/yellow]")
        return

    for res in results:
        snippet = res.text if full_text else " ".join(res.text.split())
        if not full_text and len(snippet) > 420:
            snippet = snippet[:420].rstrip() + "..."

        loc = f"page {res.page_number}, chunk {res.chunk_index}" if res.page_number else f"chunk {res.chunk_index}"
        score_color = "green" if res.score >= 0.70 else "yellow" if res.score >= 0.55 else "white"
        header = (
            f"[bold]#{res.rank}[/bold]  "
            f"[{score_color}]score {res.score:.4f}[/{score_color}]  "
            f"[dim]({res.file_type} • {loc})[/dim]"
        )
        body = f"[bold blue]{res.file_path}[/bold blue]\n\n{snippet}"
        console.print(Panel(body, title=header, title_align="left", border_style="dim"))


@app.callback(invoke_without_command=True)
def main_callback(
    version: Annotated[
        bool,
        typer.Option("--version", "-v", help="Show version and exit.", is_eager=True),
    ] = False,
) -> None:
    if version:
        console.print(f"embed-search {__version__}")
        raise typer.Exit()


@app.command()
def index(
    paths: Annotated[
        list[Path],
        typer.Argument(help="One or more directories or files to index."),
    ],
    index_dir: Annotated[
        Optional[Path],
        typer.Option("--index", "-i", help="Output directory for the vector index."),
    ] = None,
    model: Annotated[
        Optional[str],
        typer.Option("--model", "-m", help="Local model path or Hugging Face model ID."),
    ] = None,
    dim: Annotated[
        Optional[int],
        typer.Option(
            "--dim",
            "-d",
            help=f"Matryoshka embedding dimension {VALID_MRL_DIMS}. Defaults to full 768d.",
        ),
    ] = None,
    device: Annotated[
        str,
        typer.Option("--device", help="Compute device: auto, cuda, mps, or cpu."),
    ] = "auto",
    batch_size: Annotated[
        int,
        typer.Option("--batch-size", "-b", min=1, help="Batch size for embedding."),
    ] = 8,
    chunk_words: Annotated[
        int,
        typer.Option("--chunk-words", min=20, help="Target words per chunk."),
    ] = DEFAULT_TARGET_WORDS,
    overlap_words: Annotated[
        int,
        typer.Option("--overlap-words", min=0, help="Overlapping words between chunks."),
    ] = DEFAULT_OVERLAP_WORDS,
    min_words: Annotated[
        int,
        typer.Option("--min-words", min=0, help="Drop noise chunks shorter than this many words."),
    ] = DEFAULT_MIN_WORDS,
    min_chars: Annotated[
        int,
        typer.Option("--min-chars", min=0, help="Drop noise chunks shorter than this many chars."),
    ] = DEFAULT_MIN_CHARS,
    ext: Annotated[
        Optional[str],
        typer.Option("--ext", help="Comma-separated text extensions (e.g. .md,.txt,.rst)."),
    ] = None,
    include_code: Annotated[
        bool,
        typer.Option("--include-code", help="Also index common source code files (.py, .ts, .go, etc.)."),
    ] = False,
    no_pdf: Annotated[
        bool,
        typer.Option("--no-pdf", help="Skip PDF files."),
    ] = False,
    no_dedupe: Annotated[
        bool,
        typer.Option("--no-dedupe", help="Do not skip duplicate files with identical SHA-256 hashes."),
    ] = False,
    rebuild: Annotated[
        bool,
        typer.Option("--rebuild", help="Force full re-embedding instead of incremental update."),
    ] = False,
    full_multimodal: Annotated[
        bool,
        typer.Option("--full-multimodal", help="Load full 740M multimodal weights instead of 270M text-only."),
    ] = False,
) -> None:
    """Build or incrementally update the semantic search index."""
    if dim is not None and dim not in VALID_MRL_DIMS:
        err_console.print(f"[red]Error:[/red] --dim must be one of {VALID_MRL_DIMS}")
        raise typer.Exit(code=2)

    if ext:
        extensions = {e.strip() for e in ext.split(",") if e.strip()}
    else:
        extensions = set(DEFAULT_TEXT_EXTENSIONS)
    if include_code:
        extensions |= set(CODE_EXTENSIONS)

    resolved_index = resolve_index_dir(index_dir)
    resolved_model = resolve_model_path(model)
    resolved_device = detect_device(device)

    console.print(f"[bold]Model:[/bold]  {resolved_model}")
    console.print(f"[bold]Device:[/bold] {resolved_device}")
    console.print(f"[bold]Index:[/bold]  {resolved_index}")

    started = time.perf_counter()
    try:
        with console.status("Loading EmbeddingGemma 2..."):
            embedder = EmbeddingGemmaEmbedder(
                model=resolved_model,
                device=resolved_device,
                truncate_dim=dim,
                text_only=not full_multimodal,
            )

        builder = IndexBuilder(
            embedder=embedder,
            index_dir=resolved_index,
            target_words=chunk_words,
            overlap_words=overlap_words,
            min_words=min_words,
            min_chars=min_chars,
            batch_size=batch_size,
            dedupe_content=not no_dedupe,
        )
        result = builder.build(
            roots=paths,
            extensions=extensions,
            include_pdfs=not no_pdf,
            rebuild=rebuild,
            show_progress=True,
        )
    except Exception as exc:
        err_console.print(f"[red]Indexing failed:[/red] {exc}")
        raise typer.Exit(code=1)

    elapsed = time.perf_counter() - started
    table = Table(title=f"Index Complete ({elapsed:.1f}s)", show_header=False, border_style="green")
    table.add_row("Index Directory", str(result.index_dir))
    table.add_row("Vector Matrix", f"{result.total_chunks} x {result.embedding_dimension}")
    table.add_row("Total Files", str(result.total_files))
    table.add_row("Reused (Unchanged)", f"{result.reused_files} file(s), {result.reused_chunks} chunk(s)")
    table.add_row("Embedded (New/Modified)", f"{result.updated_files} file(s), {result.embedded_chunks} chunk(s)")
    if result.pruned_files:
        table.add_row("Pruned Deleted Files", str(result.pruned_files))
    if result.duplicate_files_skipped:
        table.add_row("Duplicate Files Skipped", str(len(result.duplicate_files_skipped)))
    if result.scanned_pdfs:
        table.add_row("Scanned/Empty PDFs", str(len(result.scanned_pdfs)))
    if result.failed_pdfs:
        table.add_row("Failed PDFs", str(len(result.failed_pdfs)))
    if result.imperfect_pdfs:
        table.add_row("Imperfect PDFs", str(len(result.imperfect_pdfs)))
    console.print()
    console.print(table)


@app.command()
def search(
    query: Annotated[str, typer.Argument(help="Natural-language search query.")],
    index_dir: Annotated[
        Optional[Path],
        typer.Option("--index", "-i", help="Directory containing the built index."),
    ] = None,
    model: Annotated[
        Optional[str],
        typer.Option("--model", "-m", help="Override model path or Hugging Face ID."),
    ] = None,
    top_k: Annotated[
        int,
        typer.Option("--top-k", "-k", min=1, help="Number of results to return."),
    ] = 5,
    min_score: Annotated[
        Optional[float],
        typer.Option("--min-score", help="Minimum cosine similarity threshold (e.g. 0.55)."),
    ] = None,
    file_type: Annotated[
        Optional[str],
        typer.Option("--type", "-t", help="Comma-separated file types to include (e.g. pdf,md)."),
    ] = None,
    path_contains: Annotated[
        Optional[str],
        typer.Option("--path", "-p", help="Filter results whose path contains this substring."),
    ] = None,
    unique_files: Annotated[
        bool,
        typer.Option("--unique-files", "-u", help="Return at most one top chunk per file."),
    ] = False,
    task: Annotated[
        str,
        typer.Option(
            "--task",
            help=f"EmbeddingGemma query task prompt: {', '.join(VALID_TASKS)}.",
        ),
    ] = "search",
    full: Annotated[
        bool,
        typer.Option("--full", help="Show full chunk text instead of truncated snippets."),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Print results as machine-readable JSON."),
    ] = False,
    device: Annotated[
        str,
        typer.Option("--device", help="Compute device: auto, cuda, mps, or cpu."),
    ] = "auto",
) -> None:
    """Search the local vector index for semantically similar passages."""
    resolved_index = resolve_index_dir(index_dir)
    file_types = [t.strip() for t in file_type.split(",") if t.strip()] if file_type else None

    try:
        with SearchEngine(
            resolved_index,
            model=model,
            device=device,
        ) as engine:
            # Trigger model load before timing the query itself.
            if not json_output:
                with console.status("Loading model and index..."):
                    _ = engine.embedder
            else:
                _ = engine.embedder

            t0 = time.perf_counter()
            results = engine.search(
                query,
                top_k=top_k,
                min_score=min_score,
                file_types=file_types,
                path_contains=path_contains,
                unique_files=unique_files,
                task=task,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
    except Exception as exc:
        err_console.print(f"[red]Search failed:[/red] {exc}")
        raise typer.Exit(code=1)

    if json_output:
        payload = {
            "query": query,
            "elapsed_ms": round(elapsed_ms, 2),
            "results": [r.to_dict() for r in results],
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    _render_results(query, results, full_text=full, elapsed_ms=elapsed_ms)


@app.command()
def interactive(
    index_dir: Annotated[
        Optional[Path],
        typer.Option("--index", "-i", help="Directory containing the built index."),
    ] = None,
    model: Annotated[
        Optional[str],
        typer.Option("--model", "-m", help="Override model path or Hugging Face ID."),
    ] = None,
    top_k: Annotated[
        int,
        typer.Option("--top-k", "-k", min=1, help="Initial number of results per query."),
    ] = 5,
    unique_files: Annotated[
        bool,
        typer.Option("--unique-files", "-u", help="Show at most one result per file."),
    ] = False,
    task: Annotated[
        str,
        typer.Option("--task", help=f"Query task prompt: {', '.join(VALID_TASKS)}."),
    ] = "search",
    device: Annotated[
        str,
        typer.Option("--device", help="Compute device: auto, cuda, mps, or cpu."),
    ] = "auto",
) -> None:
    """Launch a warm interactive search shell (keeps the model loaded in memory)."""
    resolved_index = resolve_index_dir(index_dir)
    current_k = top_k
    current_unique = unique_files
    current_task = task
    current_types: list[str] | None = None

    try:
        with SearchEngine(resolved_index, model=model, device=device) as engine:
            with console.status("Warming up model and index..."):
                _ = engine.embedder
            info = engine.stats()

            console.print(
                Panel(
                    f"[bold green]Ready![/bold green] Loaded [bold]{info['total_chunks']}[/bold] chunks "
                    f"across [bold]{info['unique_files']}[/bold] files ({info['embedding_dimension']}d).\n"
                    "[dim]Commands: /k <N>  /unique  /type <pdf,md|all>  /task <name>  /quit[/dim]",
                    title="embed-search interactive",
                    border_style="green",
                )
            )

            while True:
                try:
                    raw = console.input("\n[bold cyan]search>[/bold cyan] ").strip()
                except (EOFError, KeyboardInterrupt):
                    console.print("\nBye!")
                    break

                if not raw:
                    continue
                if raw in {"/quit", "/exit", "/q"}:
                    break
                if raw.startswith("/k "):
                    try:
                        current_k = max(1, int(raw.split(maxsplit=1)[1]))
                        console.print(f"[dim]top_k set to {current_k}[/dim]")
                    except ValueError:
                        console.print("[yellow]Usage: /k <integer>[/yellow]")
                    continue
                if raw == "/unique":
                    current_unique = not current_unique
                    console.print(f"[dim]unique_files = {current_unique}[/dim]")
                    continue
                if raw.startswith("/type "):
                    val = raw.split(maxsplit=1)[1].strip()
                    current_types = None if val.lower() == "all" else [t.strip() for t in val.split(",") if t.strip()]
                    console.print(f"[dim]file_types = {current_types or 'all'}[/dim]")
                    continue
                if raw.startswith("/task "):
                    val = raw.split(maxsplit=1)[1].strip().lower()
                    if val in VALID_TASKS:
                        current_task = val
                        console.print(f"[dim]task = {current_task}[/dim]")
                    else:
                        console.print(f"[yellow]Valid tasks: {', '.join(VALID_TASKS)}[/yellow]")
                    continue

                t0 = time.perf_counter()
                results = engine.search(
                    raw,
                    top_k=current_k,
                    file_types=current_types,
                    unique_files=current_unique,
                    task=current_task,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                _render_results(raw, results, elapsed_ms=elapsed_ms)
    except Exception as exc:
        err_console.print(f"[red]Interactive session failed:[/red] {exc}")
        raise typer.Exit(code=1)


@app.command()
def status(
    index_dir: Annotated[
        Optional[Path],
        typer.Option("--index", "-i", help="Directory containing the built index."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Print status as JSON."),
    ] = False,
) -> None:
    """Show statistics and diagnostics for an existing index."""
    resolved_index = resolve_index_dir(index_dir)
    try:
        with SearchEngine(resolved_index) as engine:
            info = engine.stats()
    except Exception as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1)

    if json_output:
        print(json.dumps(info, indent=2))
        return

    table = Table(title="Index Status", show_header=False, border_style="cyan")
    table.add_row("Index Directory", info["index_dir"])
    table.add_row("Model", str(info["model"]))
    table.add_row("Vectors", f"{info['vector_shape'][0]} x {info['vector_shape'][1]}")
    table.add_row("Unique Files", str(info["unique_files"]))
    table.add_row("Disk Size", _format_bytes(info["disk_bytes"]))
    if info["updated_at"]:
        table.add_row("Last Updated", str(info["updated_at"]))
    if info["chunks_by_type"]:
        breakdown = ", ".join(f"{k}: {v}" for k, v in info["chunks_by_type"].items())
        table.add_row("Chunks by Type", breakdown)
    if info["scanned_pdfs"]:
        table.add_row("Scanned/Empty PDFs", str(len(info["scanned_pdfs"])))
    if info["failed_pdfs"]:
        table.add_row("Failed PDFs", str(len(info["failed_pdfs"])))
    if info["duplicate_files_skipped"]:
        table.add_row("Duplicates Skipped", str(len(info["duplicate_files_skipped"])))
    console.print(table)


@app.command()
def doctor(
    model: Annotated[
        Optional[str],
        typer.Option("--model", "-m", help="Local model path or Hugging Face ID to verify."),
    ] = None,
    device: Annotated[
        str,
        typer.Option("--device", help="Compute device: auto, cuda, mps, or cpu."),
    ] = "auto",
) -> None:
    """Verify environment, hardware acceleration, and EmbeddingGemma 2 inference."""
    import platform
    import sentence_transformers
    import torch

    resolved_model = resolve_model_path(model)
    resolved_device = detect_device(device)

    table = Table(title="Environment Check", show_header=False, border_style="cyan")
    table.add_row("embed-search", __version__)
    table.add_row("Python", platform.python_version())
    table.add_row("PyTorch", torch.__version__)
    table.add_row("sentence-transformers", sentence_transformers.__version__)
    table.add_row("Detected Device", resolved_device)
    table.add_row("Resolved Model", resolved_model)
    console.print(table)

    try:
        t0 = time.perf_counter()
        with console.status("Loading EmbeddingGemma 2 and running smoke test..."):
            embedder = EmbeddingGemmaEmbedder(
                model=resolved_model,
                device=resolved_device,
                text_only=True,
            )
            docs = embedder.encode_documents(
                [
                    "Local semantic search indexes PDFs and Markdown files privately.",
                    "A recipe for baking sourdough bread at home.",
                ],
                titles=["search-guide", "baking"],
            )
            q = embedder.encode_query("How does private local document search work?")
            scores = docs @ q
        elapsed = time.perf_counter() - t0
    except Exception as exc:
        err_console.print(f"[red]Model smoke test failed:[/red] {exc}")
        raise typer.Exit(code=1)

    assert scores[0] > scores[1], "Expected semantic match to score higher than unrelated doc"
    console.print(
        f"[bold green]OK[/bold green] Model loaded ({embedder.embedding_dim}d on {embedder.device}) "
        f"and semantic ranking passed ({scores[0]:.4f} > {scores[1]:.4f}) in {elapsed:.2f}s."
    )


if __name__ == "__main__":
    app()
