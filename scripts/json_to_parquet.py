"""
Convert chunks_by_cat.json to parquet shards for nanochat pretraining.

Reads the "text" field from every entry across all categories and writes
parquet shards to ~/.cache/nanochat/base_data_climbmix/ (where nanochat
expects training data). The last shard is always the validation shard.

Usage:
    python -m scripts.json_to_parquet --json-file dataJson/chunks_by_cat.json
    python -m scripts.json_to_parquet --json-file dataJson/chunks_by_cat.json --shards 4 --out-dir /custom/path
"""

import os
import json
import math
import argparse
import pyarrow as pa
import pyarrow.parquet as pq

from nanochat.dataset import DATA_DIR


def main():
    parser = argparse.ArgumentParser(description="Convert chunks_by_cat.json to nanochat parquet shards")
    parser.add_argument("--json-file", required=True, help="Path to chunks_by_cat.json")
    parser.add_argument("--shards", type=int, default=4, help="Total number of shards (last = val). Default: 4")
    parser.add_argument("--out-dir", default=None, help=f"Output directory (default: {DATA_DIR})")
    args = parser.parse_args()

    out_dir = args.out_dir or DATA_DIR
    os.makedirs(out_dir, exist_ok=True)

    with open(args.json_file, "r") as f:
        data = json.load(f)

    # Collect all texts across all categories
    texts = []
    for category, entries in data.items():
        cat_texts = [e["text"] for e in entries if e.get("text", "").strip()]
        print(f"  {category}: {len(cat_texts)} chunks")
        texts.extend(cat_texts)

    print(f"\nTotal: {len(texts)} chunks ({sum(len(t) for t in texts):,} chars)")

    if len(texts) < args.shards:
        args.shards = max(2, len(texts))
        print(f"Adjusted shards to {args.shards}")

    docs_per_shard = math.ceil(len(texts) / args.shards)
    shards = [texts[i:i + docs_per_shard] for i in range(0, len(texts), docs_per_shard)]

    print(f"\nWriting {len(shards)} shards to {out_dir}")
    for i, shard_texts in enumerate(shards):
        filename = f"shard_{i:05d}.parquet"
        filepath = os.path.join(out_dir, filename)
        label = "val" if i == len(shards) - 1 else "train"
        table = pa.table({"text": shard_texts})
        pq.write_table(table, filepath)
        print(f"  {filename} ({label}, {len(shard_texts)} chunks)")

    print(f"\nDone! {len(shards) - 1} train shard(s) + 1 val shard written to {out_dir}")


if __name__ == "__main__":
    main()
