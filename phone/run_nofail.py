#!/usr/bin/env python3
"""No-forfeit phases on the phone (Termux). Resumable; only one copy can run (flock).

Same games, seats, opponent seeds and prompts as the forfeit-allowed runs, but a GBNF grammar only lets the model
name an EMPTY square, so it cannot forfeit. Three stages per model (see bench/legal.py):

  cap 0     direct answers, 12 games x (state, history)        -> results/<id>/nofail.jsonl
  cap 256   thinking capped at 256 tokens, then a forced legal answer, games 0-5 x (state, history)
  cap 4096  thinking capped at 4096 tokens, games 0-3 x state  -> results/<id>/nofail_think.jsonl
(the counts shown are the published protocol, scale 1; they live in bench/protocol.json)

Weights are downloaded once per model and deleted afterwards.

  python3 run_nofail.py                         # every model in models.json, all three stages
  python3 run_nofail.py --models qwen35-2b      # one model
  python3 run_nofail.py --caps 0 256            # skip the (very slow on a phone) 4096 stage
  python3 run_nofail.py --scale 0.5             # half the games (TTT_SCALE=0.5 does the same)
"""
import argparse, fcntl, json, os, sys, time, traceback

import run_bench as rb
import legal, protocol

ROOT = rb.ROOT
P = protocol.load()                  # game counts: bench/protocol.json, rescaled by --scale or TTT_SCALE
log = rb.log


def todo_for(cap):
    if cap == 0:                                  # same game order as run_bench.next_game
        return [(g, c) for g in range(P["games"]) for c in (("state", "history") if g % 4 < 2 else ("history", "state"))]
    return [(g, c) for g in range(P["nofail_games"][cap]) for c in P["conds"][cap]]


def run_stage(m, mon, d, path, cap, meta):
    out = d + ("/nofail.jsonl" if cap == 0 else "/nofail_think.jsonl")
    done = {(g.get("cap", 0), g["game"], g["cond"]) for g in rb.games_in(out)}
    todo = [(g, c) for g, c in todo_for(cap) if (cap, g, c) not in done]
    if not todo:
        return
    mon.path = d + f"/monitor_nofail{cap}.csv"
    mon.phase = "cooldown"
    rb.cooldown(55, 150)
    proc, load_s = rb.start_server(path, 2048 if cap == 0 else cap + 2048, d, mon)
    try:
        log(m["id"], f"nofail cap{cap}: server up in {load_s}s, {len(todo)} games to play")
        cls = legal.LegalAgent if cap == 0 else legal.ThinkLegalAgent
        agent = cls(f"http://127.0.0.1:{rb.PORT}", cap, m["style"])
        agent.merge_system = meta.get("merge_system", False)
        for g, cond in todo:
            while os.path.exists(ROOT + "/PAUSE"):
                mon.phase = "paused"
                time.sleep(15)
            rb.hot_guard(mon, m["id"])
            mon.phase = f"nofail{cap}-{cond}"

            def on_move(rec):
                ps = rb.proc_stat(proc.pid)
                rec.update(cpu_c=rb.cpu_temp(), rss_mb=round(ps[2]) if ps else None, swap_mb=round(ps[3]) if ps else None)

            res = legal.play(agent, g, cond, cap, on_move)
            with open(out, "a") as f:
                f.write(json.dumps(res) + "\n")
            log(m["id"], f"nofail cap{cap} g{g} {cond} {res['agent_mark']} -> {res['result']} ({res['secs']}s)",
                "".join(str(x["move"]) for x in res["moves"]))
    finally:
        rb.stop(proc, mon)


def run_model(m, mon, caps):
    d = f"{ROOT}/results/{m['id']}"
    os.makedirs(d, exist_ok=True)
    meta = json.loads(rb.rd(d + "/meta.json") or "{}")
    rb.SERVER_FLAGS = m.get("server_flags", [])
    rb.LL = rb.bin_for(m)
    os.environ["LD_LIBRARY_PATH"] = rb.LL
    pending = [c for c in caps if not protocol.is_done(d + f"/nofail{c}.done", P)]
    if not pending:
        return
    path = None
    try:
        log(m["id"], "download")
        path, _, _ = rb.download(m, mon)
        for cap in pending:
            run_stage(m, mon, d, path, cap, meta)
            protocol.mark_done(d + f"/nofail{cap}.done", P)
    finally:
        mon.path = None
        if path and os.path.exists(path):
            os.remove(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", help="ids from models.json (default: all)")
    ap.add_argument("--scale", type=float, default=None, help="multiply every game count by this (default 1, the published protocol)")
    ap.add_argument("--caps", nargs="+", type=int, default=[0, 256, 4096], choices=[0, 256, 4096])
    a = ap.parse_args()
    global P
    if a.scale is not None:
        P = protocol.load(a.scale)
    lock = open(ROOT + "/nofail.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another run_nofail.py is already running")
        return
    while True:                                   # the phone has one llama-server slot: wait for run_bench.py
        try:
            with open(ROOT + "/run.lock", "a") as f:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(f, fcntl.LOCK_UN)
            break
        except OSError:
            log("run_bench.py is running; waiting")
            time.sleep(120)
    os.system("termux-wake-lock 2>/dev/null")
    mon = rb.Monitor()
    mon.start()
    models = [m for m in json.load(open(ROOT + "/models.json")) if not a.models or m["id"] in a.models]
    for attempt in (1, 2):
        for m in models:
            try:
                run_model(m, mon, a.caps)
            except Exception as e:
                log(m["id"], "FAILED attempt", attempt, repr(e))
                traceback.print_exc()
    os.system("termux-wake-unlock 2>/dev/null")
    log("NOFAIL_DONE")


if __name__ == "__main__":
    main()
