#!/bin/sh
# The main PC run: every non-optional model in desktop_models.json, all phases. Resumable: run it again after an interruption.
# Pin a card with --gpu (index or name fragment from nvidia-smi), e.g.:  ./run_main.sh --gpu "1080 Ti"
cd "$(dirname "$0")" || exit 1
exec python3 desktop_bench.py "$@"
