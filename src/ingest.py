"""Document ingestion (PDF and Markdown) and text chunking with page metadata."""

from dataclasses import dataclass
from pathlib import Path
import re

import pymupdf


@dataclass(frozen=True)
class DocumentChunk:
    """A single text chunk with source and page metadata."""

    chunk_id: str
    text: str
    source: str
    page: int
    chunk_index: int


def load_pdf(path: Path) -> list[tuple[int, str]]:
    """Extract (1-indexed page_number, text) pairs from a PDF file."""
    pages: list[tuple[int, str]] = []
    with pymupdf.open(path) as doc:
        for idx, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append((idx, text))
    return pages


def load_markdown(path: Path) -> list[tuple[int, str]]:
    """Load a Markdown file as a single page (page 1)."""
    text = path.read_text(encoding="utf-8").strip()
    return [(1, text)] if text else []


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Split text into overlapping chunks, preferring whitespace boundaries."""
    cleaned = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step_back = min(overlap, chunk_size // 2)

    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        if end < len(cleaned):
            # Try to break at a whitespace boundary in the latter half of the window.
            split_at = cleaned.rfind(" ", start + chunk_size // 2, end)
            if split_at != -1:
                end = split_at

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(cleaned):
            break
        start = max(end - step_back, start + 1)

    return chunks


def ingest_files(
    paths: list[Path], chunk_size: int = 800, overlap: int = 150
) -> list[DocumentChunk]:
    """Ingest PDF and Markdown files into DocumentChunk objects."""
    all_chunks: list[DocumentChunk] = []

    for path in paths:
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            pages = load_pdf(path)
        elif suffix in {".md", ".markdown"}:
            pages = load_markdown(path)
        else:
            continue

        chunk_counter = 0
        for page_num, page_text in pages:
            for piece in chunk_text(page_text, chunk_size=chunk_size, overlap=overlap):
                chunk_id = f"{path.name}::p{page_num}::c{chunk_counter}"
                all_chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        text=piece,
                        source=path.name,
                        page=page_num,
                        chunk_index=chunk_counter,
                    )
                )
                chunk_counter += 1

    return all_chunks
