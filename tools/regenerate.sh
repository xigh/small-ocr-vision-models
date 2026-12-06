#!/bin/sh
# Rebuilds CATALOG.md, catalog/*.md and docs/index.html from data/, offline (gen_ocr.py never touches the network).
set -e
cd "$(dirname "$0")/.."
python3 tools/gen_ocr.py
