#!/usr/bin/env bash
set -euo pipefail

python -m venv --system-site-packages .venv
./.venv/bin/pip install transformers datasets sentencepiece

echo "Bootstrap complete."
echo "Use ./.venv/bin/python for runs."
