#!/usr/bin/env python3
"""Turn raw benchmark logs into one tidy results table (CSV), one row per model x device x setting.

Raw logs have the same layout whichever runner produced them:
    <results_dir>/<model_id>/{games.jsonl, nofail.jsonl, nofail_think.jsonl, meta.json}

  games.jsonl         forfeits allowed: cap 0 = direct, cap 256 / 4096 = thinking with that token cap
  nofail.jsonl        grammar-constrained (cannot forfeit): direct
  nofail_think.jsonl  grammar-constrained: thinking capped at 256 / 4096 tokens, then a forced legal answer

Usage (stdlib only):
  python summarize.py --source phone/results="OnePlus Nord N10 5G (CPU, Termux)" \\
                      --source pc/results_desktop="GTX 1080 Ti 11GB" \\
                      --device-map device_map.json --notes ../results/<run>/inputs/model_notes.json \\
                      --out ../results/<run>/results.csv [--verify]

--source DIR=DEVICE   a results directory and the device that produced it (repeat for several devices).
--device-map FILE     optional JSON {"<model_id>": "<device>"}: per-model device override for sources that mix devices.
--notes FILE          optional JSON {"<model_id>": {"note": "...", "invalid": ["direct", ...]}} (see results/2026-12_baseline/inputs/model_notes.json).
--verify              replay every logged game from its recorded plies and check the logged result (stops on a mismatch).
"""
import argparse, csv, json, math, os, statistics, sys

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
FILES = [("games.jsonl", {0: "direct", 256: "think256", 4096: "think4096"}),
         ("nofail.jsonl", {0: "nofail_direct"}),
         ("nofail_think.jsonl", {256: "nofail_think256", 4096: "nofail_think4096"})]
ORDER = ["direct", "think256", "think4096", "nofail_direct", "nofail_think256", "nofail_think4096"]
COLUMNS = ["model_id", "model_name", "source_repo", "quant", "device", "runtime", "setting", "scale", "valid", "games", "wins", "draws",
           "losses", "forfeits", "score", "win_rate", "win_rate_ci95_low", "win_rate_ci95_high", "forfeit_rate",
           "mean_moves_to_win", "agent_moves", "optimal_move_rate", "informative_moves", "informative_optimal_rate",
           "informative_chance_rate", "win_taken_rate", "block_rate", "forced_answer_rate", "mean_tokens_per_reply",
           "mean_sec_per_game", "score_state", "score_history", "file_gb", "bench_prefill_tps", "bench_decode_tps", "note"]


def winner(b):
    for i, j, k in LINES:
        if b[i] != "." and b[i] == b[j] == b[k]:
            return b[i]
    return "draw" if "." not in b else None


def verify(g):
    """Replay a logged game and check it against its recorded result."""
    b, turn = "." * 9, "X"
    for mark, sq in g["plies"]:
        assert mark == turn and b[sq - 1] == "." and winner(b) is None, "illegal ply"
        b = b[:sq - 1] + mark + b[sq:]
        turn = "O" if turn == "X" else "X"
    assert b == g["final"], "final board mismatch"
    w = winner(b)
    if g["result"] == "forfeit":
        assert w is None and turn == g["agent_mark"], "bad forfeit"
    else:
        want = "draw" if w == "draw" else "win" if w == g["agent_mark"] else "loss"
        assert want == g["result"], f"result {g['result']} but replay says {want}"
    assert g["agent_mark"] == ("X" if g["game"] % 2 == 0 else "O"), "wrong seat"


def wilson(k, n, z=1.96):
    if not n:
        return None, None
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else None


def score(games):
    return (sum(g["result"] == "win" for g in games) + 0.5 * sum(g["result"] == "draw" for g in games)) / len(games) if games else None


def read_jsonl(path):
    out = []
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                out.append(json.loads(line))
    return out


def rows_for(model_dir, device, note, invalid, do_verify, runtime_override=None):
    mid = os.path.basename(model_dir.rstrip("/\\"))
    meta = {}
    if os.path.exists(os.path.join(model_dir, "meta.json")):
        meta = json.load(open(os.path.join(model_dir, "meta.json"), encoding="utf-8"))
    runtime = runtime_override or meta.get("llama_commit") or meta.get("runtime") or ""
    if len(runtime) == 40 and all(c in "0123456789abcdef" for c in runtime):
        runtime = "llama.cpp " + runtime[:10]
    out = []
    for fname, caps in FILES:
        games = read_jsonl(os.path.join(model_dir, fname))
        for cap, setting in caps.items():
            gs = [g for g in games if g.get("cap", 0) == cap]
            if not gs:
                continue
            if do_verify:
                for g in gs:
                    verify(g)
            n = len(gs)
            res = {k: sum(g["result"] == k for g in gs) for k in ("win", "draw", "loss", "forfeit")}
            moves = [m for g in gs for m in g["moves"] if m.get("move") is not None]
            inf = [m for m in moves if len(m["optimal"]) < m["board"].count(".")]
            atts = [a for g in gs for m in g["moves"] for a in m["attempts"]]
            had_win = [m for m in moves if m["had_win"]]
            had_blk = [m for m in moves if m["had_block"]]
            lo, hi = wilson(res["win"], n)
            st = [g for g in gs if g["cond"] == "state"]
            hi_g = [g for g in gs if g["cond"] == "history"]
            out.append({
                "model_id": mid, "model_name": meta.get("name", mid), "source_repo": meta.get("source", ""),
                "quant": meta.get("quant", ""), "device": device, "runtime": runtime, "setting": setting,
                "scale": (meta.get("protocol") or {}).get("scale", 1), "valid": "no" if setting in invalid else "yes", "games": n, "wins": res["win"], "draws": res["draw"],
                "losses": res["loss"], "forfeits": res["forfeit"], "score": score(gs), "win_rate": res["win"] / n,
                "win_rate_ci95_low": lo, "win_rate_ci95_high": hi, "forfeit_rate": res["forfeit"] / n,
                "mean_moves_to_win": mean([g["agent_moves"] for g in gs if g["result"] == "win"]),
                "agent_moves": len(moves),
                "optimal_move_rate": mean([1.0 if m["is_optimal"] else 0.0 for m in moves]),
                "informative_moves": len(inf),
                "informative_optimal_rate": mean([1.0 if m["is_optimal"] else 0.0 for m in inf]),
                # chance level of the previous column: a uniformly random legal move on the same positions
                "informative_chance_rate": mean([len(m["optimal"]) / m["board"].count(".") for m in inf]),
                "win_taken_rate": (sum(m["took_win"] for m in had_win) / len(had_win)) if had_win else None,
                "block_rate": (sum(m["blocked"] for m in had_blk) / len(had_blk)) if had_blk else None,
                "forced_answer_rate": mean([1.0 if a.get("forced") else 0.0 for a in atts]) if cap else None,
                "mean_tokens_per_reply": mean([a.get("gen_n") for a in atts]),
                "mean_sec_per_game": mean([g["secs"] for g in gs]),
                "score_state": score(st), "score_history": score(hi_g),
                "file_gb": round(meta["file_bytes"] / 1e9, 2) if meta.get("file_bytes") else meta.get("file_gb"),
                "bench_prefill_tps": (meta.get("bench") or {}).get("prefill_tps"),
                "bench_decode_tps": (meta.get("bench") or {}).get("decode_tps"),
                "note": note})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", action="append", required=True, metavar="DIR=DEVICE")
    ap.add_argument("--device-map")
    ap.add_argument("--notes")
    ap.add_argument("--runtime-map", help='optional JSON {"<model_id or device>": "llama.cpp build"} for runs whose meta.json has no build id (a model id wins over a device)')
    ap.add_argument("--out", required=True)
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    dmap = json.load(open(a.device_map, encoding="utf-8")) if a.device_map else {}
    notes = json.load(open(a.notes, encoding="utf-8")) if a.notes else {}
    rmap = json.load(open(a.runtime_map, encoding="utf-8")) if a.runtime_map else {}
    rows = []
    for src in a.source:
        path, _, device = src.partition("=")
        if not device:
            sys.exit("--source needs DIR=DEVICE")
        for d in sorted(os.listdir(path)):
            md = os.path.join(path, d)
            if not os.path.isdir(md):
                continue
            n = notes.get(d, {})
            dev = dmap.get(d, device)
            rows += rows_for(md, dev, n.get("note", ""), n.get("invalid", []), a.verify, rmap.get(d) or rmap.get(dev))
    rows.sort(key=lambda r: (r["model_id"], r["device"], ORDER.index(r["setting"])))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r[k] is None else round(r[k], 4) if isinstance(r[k], float) else r[k]) for k in COLUMNS})
    print(f"wrote {len(rows)} rows for {len({r['model_id'] for r in rows})} models to {a.out}")


if __name__ == "__main__":
    main()
