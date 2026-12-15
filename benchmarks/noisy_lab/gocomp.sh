#!/bin/sh
# Run the lab with the competitors' own venv (pybads, ...); see README.md for how to build it.
: "${COMP:?set COMP to the competitor venv}"
cd "$(dirname "$0")" && exec ./capped.sh "$COMP/bin/python" lab.py "$@"
