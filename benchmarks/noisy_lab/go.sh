#!/bin/sh
cd "$(dirname "$0")" && exec ./capped.sh uv run --no-sync python lab.py "$@"
