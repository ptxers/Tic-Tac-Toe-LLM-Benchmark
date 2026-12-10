#!/usr/bin/env python3
"""Print a Markdown comparison table (score per model and setting) from one or more results CSVs.

  python leaderboard.py ../results/*/results.csv                  # sorted by the thinking-256 score
  python leaderboard.py ../results/*/results.csv --sort direct
  python leaderboard.py ../results/*/results.csv --metric informative_optimal_rate

score = (wins + 0.5 x draws) / games, so 1.0 means the model won every game and 0 means it lost or forfeited every
game. A '*' marks a setting flagged valid=no in the CSV. The number of games behind each cell is in the CSV
(games column); it is small, so read differences of a few hundredths as ties.
"""
import argparse, csv, glob, sys

SETTINGS = ["direct", "think256", "think4096", "nofail_direct", "nofail_think256", "nofail_think4096"]
HEAD = {"direct": "direct", "think256": "think 256", "think4096": "think 4096",
        "nofail_direct": "direct, no-forfeit", "nofail_think256": "think 256, no-forfeit", "nofail_think4096": "think 4096, no-forfeit"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--metric", default="score", help="any numeric CSV column (default score)")
    ap.add_argument("--sort", default="think256", choices=SETTINGS)
    a = ap.parse_args()
    files = [f for pat in a.csv for f in sorted(glob.glob(pat))]
    rows = [r for f in files for r in csv.DictReader(open(f, encoding="utf-8"))]
    models = {}
    for r in rows:
        m = models.setdefault(r["model_id"], {"name": r["model_name"], "quant": r["quant"], "cells": {}})
        cell = f"{float(r[a.metric]):.2f}" if r[a.metric] != "" else "-"
        if r["valid"] == "no":
            cell += "*"
        m["cells"].setdefault(r["setting"], []).append(cell)
    def key(item):
        c = item[1]["cells"].get(a.sort)
        try:
            return -float(c[0].rstrip("*"))
        except (TypeError, ValueError):
            return 1
    print("| Model | Quant | " + " | ".join(HEAD[s] for s in SETTINGS) + " |")
    print("|---|---|" + "---:|" * len(SETTINGS))
    for mid, m in sorted(models.items(), key=key):
        cells = ["/".join(m["cells"].get(s, ["-"])) for s in SETTINGS]
        print(f"| {m['name']} | {m['quant']} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
