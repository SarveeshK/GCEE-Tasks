import argparse
from pathlib import Path
from tqdm import tqdm

from src.core.io_utils import write_jsonl
from src.core.pdf_processor import chunk_pdf


def run(pdf_dir: Path, group: str, chunk_size: int = 450, overlap: int = 75) -> None:
    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDFs found in {pdf_dir.resolve()}")

    chunks = [
        chunk
        for pdf_path in tqdm(pdf_files, desc=f"Chunking [{group}]")
        for chunk in chunk_pdf(pdf_path, source_group=group, chunk_size=chunk_size, overlap=overlap)
    ]
    out_path = Path("data/chunks") / f"{group}_chunks.jsonl"
    write_jsonl(out_path, (c.to_dict() for c in chunks))
    print(f"Saved {len(chunks)} chunks -> {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract text and chunk PDFs into JSONL.")
    parser.add_argument("--pdf_dir", type=Path, default=Path("data/raw_pdfs/ogmp"))
    parser.add_argument("--group", type=str, default="ogmp")
    args = parser.parse_args()
    run(args.pdf_dir, args.group)
