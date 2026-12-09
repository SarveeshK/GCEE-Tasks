import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

import pymupdf

_HYPHEN_RE = re.compile(r"([A-Za-z]+)-\s+([A-Za-z]+)")
_SPACE_RE = re.compile(r"\s+")


@dataclass(slots=True)
class DocumentChunk:
    chunk_id: str
    source_group: str
    source_file: str
    page: int
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def clean_page_text(raw_text: str) -> str:
    lines = [line.strip() for line in raw_text.splitlines() if line.strip() and not (line.strip().isdigit() and len(line.strip()) <= 4)]
    return _SPACE_RE.sub(" ", _HYPHEN_RE.sub(r"\1\2", " ".join(lines))).strip()


def iter_clean_pages(pdf_path: Path) -> Iterator[tuple[int, str]]:
    with pymupdf.open(pdf_path) as doc:
        for page_idx, page in enumerate(doc, start=1):
            cleaned = clean_page_text(page.get_text("text"))
            if cleaned:
                yield page_idx, cleaned


def chunk_pdf(pdf_path: Path, source_group: str, chunk_size: int = 450, overlap: int = 75) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    step, chunk_idx = chunk_size - overlap, 0

    for page_num, text in iter_clean_pages(pdf_path):
        words = text.split()
        for start in range(0, len(words), step):
            chunk_idx += 1
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{pdf_path.stem}_c{chunk_idx:04d}",
                    source_group=source_group,
                    source_file=pdf_path.name,
                    page=page_num,
                    text=" ".join(words[start : start + chunk_size]),
                )
            )
            if start + chunk_size >= len(words):
                break
    return chunks
