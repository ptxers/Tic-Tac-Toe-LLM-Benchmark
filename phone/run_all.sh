#!/bin/sh
# Whole phone benchmark, resumable: re-run this after any crash or reboot and it carries on where it stopped.
# Keep the phone plugged in. `touch PAUSE` pauses between games, `rm PAUSE` resumes.
cd "$(dirname "$0")" || exit 1
python3 forks.py                      # third-party llama.cpp builds for Dory and Dhir (skipped when built); optional
python3 -u run_bench.py   >> run.log 2>&1      # direct, 256 and 4096-token thinking (forfeits allowed)
python3 -u run_nofail.py  >> nofail.log 2>&1   # the grammar-constrained (no-forfeit) versions
