"""
Convert a directory of PDF files to parquet shards for nanochat pretraining.

Each PDF becomes one document (one row with a 'text' column).
Shards are written to ~/.cache/nanochat/base_data_climbmix/ by default,
which is exactly where the nanochat dataloader looks for data.

The last shard is always the validation shard (matching nanochat convention).

Usage:
    python -m scripts.pdf_to_parquet --pdf-dir /path/to/pdfs
    python -m scripts.pdf_to_parquet --pdf-dir /path/to/pdfs --shards 4 --out-dir /custom/path
"""

import os
import math
import argparse
import pyarrow as pa
import pyarrow.parquet as pq

from nanochat.dataset import DATA_DIR


def extract_text_from_pdf(pdf_path):
    try:
        import fitz  # pymupdf
    except ImportError:
        raise ImportError("pymupdf is required: pip install pymupdf")

    doc = fitz.open(pdf_path)
    pages = []
    for page in doc:
        pages.append(page.get_text())
    doc.close()
    return "\n".join(pages).strip()


def main():
    parser = argparse.ArgumentParser(description="Convert PDFs to nanochat parquet shards")
    parser.add_argument("--pdf-dir", required=True, help="Directory containing PDF files")
    parser.add_argument("--shards", type=int, default=4, help="Total number of shards (last = val). Default: 4")
    parser.add_argument("--out-dir", default=None, help=f"Output directory (default: {DATA_DIR})")
    args = parser.parse_args()

    out_dir = args.out_dir or DATA_DIR
    os.makedirs(out_dir, exist_ok=True)

    # Collect PDFs
    pdf_paths = sorted([
        os.path.join(args.pdf_dir, f)
        for f in os.listdir(args.pdf_dir)
        if f.lower().endswith(".pdf")
    ])
    if not pdf_paths:
        raise ValueError(f"No PDF files found in {args.pdf_dir}")
    print(f"Found {len(pdf_paths)} PDFs in {args.pdf_dir}")

    # Extract text
    texts = []
    for i, path in enumerate(pdf_paths):
        print(f"  [{i+1}/{len(pdf_paths)}] {os.path.basename(path)}", end="", flush=True)
        text = extract_text_from_pdf(path)
        if text:
            texts.append(text)
            print(f" ({len(text):,} chars)")
        else:
            print(" (skipped — no text extracted)")

    print(f"\nExtracted text from {len(texts)} PDFs ({sum(len(t) for t in texts):,} total chars)")

    if len(texts) < args.shards:
        args.shards = max(2, len(texts))
        print(f"Adjusted shards to {args.shards} (fewer docs than requested shards)")

    # Split into shards
    docs_per_shard = math.ceil(len(texts) / args.shards)
    shards = [texts[i:i + docs_per_shard] for i in range(0, len(texts), docs_per_shard)]
    # Ensure we have exactly args.shards shards (last might be smaller)
    while len(shards) < args.shards:
        shards.append([])

    print(f"\nWriting {len(shards)} shards to {out_dir}")
    for i, shard_texts in enumerate(shards):
        filename = f"shard_{i:05d}.parquet"
        filepath = os.path.join(out_dir, filename)
        label = "val" if i == len(shards) - 1 else "train"
        table = pa.table({"text": shard_texts})
        pq.write_table(table, filepath)
        print(f"  {filename} ({label}, {len(shard_texts)} docs)")

    print(f"\nDone! {len(shards) - 1} train shard(s) + 1 val shard written to {out_dir}")


if __name__ == "__main__":
    main()
