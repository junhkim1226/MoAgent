#!/bin/bash
set -e

SCRIPT_FULL_PATH=$(realpath "$0")
SCRIPT_DIR=$(dirname "$SCRIPT_FULL_PATH")

if ! command -v uv &> /dev/null; then
    echo "uv not found. Install uv first: https://docs.astral.sh/uv/"
    exit 1
fi

echo "--- Setting up Main MoAgent Environment (Python 3.11) ---"
uv sync --python 3.11

if [ -d "$SCRIPT_DIR/external/codes/DeepDTAGen" ]; then
    echo "--- Setting up optional DeepDTAGen Environment (Python 3.8) ---"
    ln -sf "$SCRIPT_DIR/external/tomls/DeepDTAGen/pyproject.toml" \
        "$SCRIPT_DIR/external/codes/DeepDTAGen/pyproject.toml"
    cd "$SCRIPT_DIR/external/codes/DeepDTAGen"
    uv sync --python 3.8
else
    echo "--- Skipping optional DeepDTAGen setup ---"
    echo "Place or clone DeepDTAGen at external/codes/DeepDTAGen to enable DTI inference."
fi

echo "--- Setup Complete ---"
echo "Main env: .venv"
echo "Run with: uv run moagent --help"
