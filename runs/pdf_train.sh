#!/bin/bash

# Train a small language model on chunks_by_cat.json, on Mac (MPS/CPU).
# Modeled after runs/runcpu.sh — expects Mac M-series, ~30-60 min total.
#
# Usage:
#   bash runs/pdf_train.sh dataJson/chunks_by_cat.json
#
# Or set the JSON_FILE env var:
#   JSON_FILE=dataJson/chunks_by_cat.json bash runs/pdf_train.sh

set -e

JSON_FILE="${1:-${JSON_FILE:-dataJson/chunks_by_cat.json}}"
if [ ! -f "$JSON_FILE" ]; then
    echo "Error: file not found: $JSON_FILE"
    echo "  Usage: bash runs/pdf_train.sh dataJson/chunks_by_cat.json"
    exit 1
fi

export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat"
mkdir -p $NANOCHAT_BASE_DIR

# Setup venv
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra cpu
source .venv/bin/activate

# Install pyarrow if not already present (needed by json_to_parquet)
uv pip install pyarrow -q

# Convert JSON chunks to parquet shards
echo ""
echo "=== Converting JSON to parquet ==="
python -m scripts.json_to_parquet --json-file "$JSON_FILE" --shards 4

# Train tokenizer on the PDF corpus
echo ""
echo "=== Training tokenizer ==="
python -m scripts.tok_train --max-chars=500000000
python -m scripts.tok_eval

# Train a small d6 model (same settings as runcpu.sh, tuned for M-series Mac)
# ~30 min on M3 Max; M4 16GB should be similar
echo ""
echo "=== Pretraining ==="
python -m scripts.base_train \
    --depth=6 \
    --head-dim=64 \
    --window-pattern=L \
    --max-seq-len=512 \
    --device-batch-size=32 \
    --total-batch-size=16384 \
    --eval-every=100 \
    --eval-tokens=524288 \
    --core-metric-every=-1 \
    --sample-every=100 \
    --num-iterations=500

# Eval
echo ""
echo "=== Evaluating ==="
python -m scripts.base_eval --device-batch-size=1 --split-tokens=16384 --max-per-task=16

echo ""
echo "=== Done! ==="
echo "You can now chat with the model:"
echo "  python -m scripts.chat_cli -p 'Hello'"
