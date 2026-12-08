#!/usr/bin/env bash
# Create an isolated environment for G1 -> T2 retargeting.
#
# Usage:
#   bash g1_to_t2/setup_env.sh
#
# Overrides:
#   ENV_NAME=<name>          conda env name (default: php-g1-to-t2)
#   PYTHON_VERSION=<version> Python version (default: 3.11, holosoma_retargeting pins numpy 2.3.5)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
RETARGETING_DIR="$REPO_ROOT/thirdparty/holosoma/src/holosoma_retargeting"
ENV_NAME="${ENV_NAME:-php-g1-to-t2}"
PYTHON_VERSION="${PYTHON_VERSION:-3.11}"

if ! command -v conda >/dev/null 2>&1; then
    echo "ERROR: conda is required but was not found on PATH" >&2
    exit 1
fi
if [ ! -f "$RETARGETING_DIR/pyproject.toml" ]; then
    echo "ERROR: $RETARGETING_DIR is missing; run: git submodule update --init thirdparty/holosoma" >&2
    exit 1
fi

if conda run -n "$ENV_NAME" python --version >/dev/null 2>&1; then
    echo "[setup] Reusing conda env: $ENV_NAME"
else
    echo "[setup] Creating conda env: $ENV_NAME (Python $PYTHON_VERSION)"
    conda create --yes --name "$ENV_NAME" "python=$PYTHON_VERSION" pip \
        --override-channels --channel conda-forge
fi

echo "[setup] Installing holosoma_retargeting (OmniRetarget) and g1_to_t2"
conda run -n "$ENV_NAME" python -m pip install --upgrade pip
conda run -n "$ENV_NAME" python -m pip install --editable "$RETARGETING_DIR"
conda run -n "$ENV_NAME" python -m pip install --editable "$SCRIPT_DIR[test]"

echo "[setup] Done. Activate with:"
echo "    conda activate $ENV_NAME"
