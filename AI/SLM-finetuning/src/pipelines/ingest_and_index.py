import argparse
from pathlib import Path
from tqdm import tqdm

from src.core.config import load_config
from src.core.io_utils import write_jsonl
from src.core.pdf_processor import chunk_pdf


def run(pdf_dir: Path, group: str) -> None:
    cfg = load_config()
    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDFs found in {pdf_dir.resolve()}")

    chunks = []
    for pdf_path in tqdm(pdf_files, desc=f"Chunking [{group}]"):
        chunks.extend(
            chunk_pdf(
                pdf_path,
                source_group=group,
                chunk_size=cfg.chunk_size_words,
                overlap=cfg.chunk_overlap_words,
            )
        )

    chunks_path = cfg.data_dir / "chunks" / f"{group}_chunks.jsonl"
    write_jsonl(chunks_path, (c.to_dict() for c in chunks))
    print(f"Saved {len(chunks)} chunks -> {chunks_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract text and chunk PDFs into JSONL.")
    parser.add_argument("--pdf_dir", type=Path, default=Path("data/raw_pdfs/ogmp"))
    parser.add_argument("--group", type=str, default="ogmp")
    args = parser.parse_args()
    run(args.pdf_dir, args.group)
