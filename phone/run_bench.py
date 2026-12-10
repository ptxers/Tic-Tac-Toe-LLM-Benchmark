#!/usr/bin/env python3
"""On-phone orchestrator (Termux, Linux works too). Resumable; only one copy can run (flock).

Per model: download -> cool down -> llama-bench -> llama-server -> games
(state and history interleaved) -> delete weights. Everything lands in
<ROOT>/results/<id>/. Touch <ROOT>/PAUSE to pause between games.
TTT_SCALE=0.5 (or 2, ...) rescales every game count at once, see bench/protocol.json.

ROOT is this folder (override with TTT_ROOT). llama.cpp binaries come from LLAMA_BIN
(default ~/llama.cpp/build/bin); a model entry with a "bin" key (a third-party fork build,
relative to ROOT or absolute) overrides it.
"""
import fcntl, glob, json, os, resource, signal, subprocess, sys, threading, time, traceback, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bench"))
import protocol, ttt

ROOT = os.environ.get("TTT_ROOT", HERE)
LL = DEFAULT_LL = os.environ.get("LLAMA_BIN", os.path.expanduser("~/llama.cpp/build/bin"))
MD = ROOT + "/models"


def bin_for(m):
    """Directory holding llama-server and llama-bench for model entry m."""
    b = m.get("bin")
    return (b if os.path.isabs(b) else os.path.join(ROOT, b)) if b else DEFAULT_LL
PORT = 8765
P = protocol.load()               # game counts: bench/protocol.json, rescaled by TTT_SCALE (default 1)
DEFAULTS = {"games": P["games"], "think_caps": [256, 4096], "think_temperature": P["think_temperature"],
            # per cap: decisive (win/loss/forfeit) games wanted per condition
            "think_decisive": {str(c): v for c, v in P["decisive"].items()},
            "think_conds": {str(c): v for c, v in P["conds"].items()}}


def config():
    """Re-read before every phase so settings can change mid-run."""
    try:
        with open(ROOT + "/config.json") as f:
            return dict(DEFAULTS, **json.load(f))
    except Exception:
        return dict(DEFAULTS)
os.environ["LD_LIBRARY_PATH"] = LL + ":" + os.environ.get("LD_LIBRARY_PATH", "")
TCK = os.sysconf("SC_CLK_TCK")


def log(*a):
    line = time.strftime("[%m-%d %H:%M:%S] ") + " ".join(str(x) for x in a)
    print(line, flush=True)


def rd(p):
    try:
        with open(p) as f:
            return f.read().strip()
    except Exception:
        return None


ZONES = {}
for z in glob.glob("/sys/class/thermal/thermal_zone*"):
    ZONES.setdefault(rd(z + "/type") or "?", z + "/temp")


def zone(pred):
    out = []
    for name, p in ZONES.items():
        if pred(name):
            v = rd(p)
            if v and v.lstrip("-").isdigit():
                x = int(v) / 1000 if abs(int(v)) > 1000 else int(v)
                if 0 < x < 130:
                    out.append(x)
    return max(out) if out else None


def cpu_temp():
    return zone(lambda n: n.startswith("cpu") and n.endswith("-usr"))


def proc_stat(pid):
    """(cpu seconds, major faults, RSS MB, swapped MB) of a process."""
    s = rd(f"/proc/{pid}/stat")
    if not s:
        return None
    f = s.rsplit(")", 1)[1].split()
    st = {l.split(":")[0]: l.split()[1] for l in (rd(f"/proc/{pid}/status") or "").splitlines() if l.startswith(("VmRSS", "VmSwap"))}
    return ((int(f[11]) + int(f[12])) / TCK, int(f[9]),
            int(st.get("VmRSS", 0)) / 1024, int(st.get("VmSwap", 0)) / 1024)


class Monitor(threading.Thread):
    COLS = "t,phase,cpu_c,skin_c,batt_c,big_mhz,little_mhz,avail_mb,swap_mb,rss_mb,proc_swap_mb,cpu_cores,majflt"

    def __init__(s):
        super().__init__(daemon=True)
        s.path, s.phase, s.pid, s.prev = None, "idle", None, None

    def run(s):
        while True:
            try:
                s.sample()
            except Exception:
                pass
            time.sleep(2)

    def sample(s):
        if not s.path:
            return
        mi = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
        now, cores, ps = time.time(), None, proc_stat(s.pid) if s.pid else None
        if ps and s.prev and s.prev[0] == s.pid:
            cores = round((ps[0] - s.prev[2]) / (now - s.prev[1]), 3)
        s.prev = (s.pid, now, ps[0]) if ps else None
        f6 = rd("/sys/devices/system/cpu/cpu6/cpufreq/scaling_cur_freq")
        f0 = rd("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
        row = [round(now, 1), s.phase, cpu_temp(), zone(lambda n: n == "skin-therm-step"),
               zone(lambda n: n == "battery"), int(f6) // 1000 if f6 else None, int(f0) // 1000 if f0 else None,
               mi["MemAvailable"] // 1024, (mi["SwapTotal"] - mi["SwapFree"]) // 1024,
               round(ps[2]) if ps else None, round(ps[3]) if ps else None, cores, ps[1] if ps else None]
        new = not os.path.exists(s.path)
        with open(s.path, "a") as f:
            if new:
                f.write(s.COLS + "\n")
            f.write(",".join("" if v is None else str(v) for v in row) + "\n")


def cooldown(target=48.0, limit=240):
    t0 = time.time()
    while time.time() - t0 < limit:
        c = cpu_temp()
        if c is None or c <= target:
            break
        time.sleep(5)
    return {"waited_s": round(time.time() - t0), "cpu_c": cpu_temp()}


def hot_guard(mon, who):
    """Rest the phone between games if battery or skin gets hot."""
    batt = lambda: zone(lambda n: n == "battery") or 0
    skin = lambda: zone(lambda n: n == "skin-therm-step") or 0
    if batt() >= 43 or skin() >= 47:
        log(who, "hot: pausing, battery", batt(), "skin", skin())
        mon.phase = "thermal-pause"
        while batt() >= 39 or skin() >= 43:
            time.sleep(20)
        log(who, "cooled, resuming")


def hf_size(repo, fname):
    u = f"https://huggingface.co/api/models/{repo}/tree/main"
    with urllib.request.urlopen(u, timeout=30) as r:
        return next(f["size"] for f in json.load(r) if f["path"] == fname)


def download(m, mon):
    path = f"{MD}/{m['file']}"
    size = hf_size(m["gguf_repo"], m["file"])
    url = f"https://huggingface.co/{m['gguf_repo']}/resolve/main/{m['file']}"
    mon.phase = "download"
    t0 = time.time()
    for attempt in range(6):
        have = os.path.getsize(path) if os.path.exists(path) else 0
        if have == size:
            return path, size, round(time.time() - t0)
        if have > size:
            os.remove(path)
        subprocess.run(["curl", "-fsSL", "-C", "-", "--retry", "5", "--speed-limit", "20000",
                        "--speed-time", "90", "-o", path, url])
        time.sleep(5)
    if os.path.exists(path) and os.path.getsize(path) == size:
        return path, size, round(time.time() - t0)
    raise RuntimeError("download failed or size mismatch")


def llama_bench(path, d, mon):
    mon.phase = "llama-bench"
    p = subprocess.Popen([LL + "/llama-bench", "-m", path, "-t", "2", "-p", "256", "-n", "64", "-r", "3", "-o", "json"],
                         stdout=subprocess.PIPE, stderr=open(d + "/bench.err", "w"), text=True)
    mon.pid = p.pid
    try:
        out, _ = p.communicate(timeout=1500)
    except subprocess.TimeoutExpired:
        p.kill()
        return {"error": "timeout"}
    finally:
        mon.pid = None
    try:
        res = {}
        for row in json.loads(out):
            res["prefill_tps" if row["n_prompt"] else "decode_tps"] = round(row["avg_ts"], 2)
        return res
    except Exception:
        return {"error": f"rc={p.returncode}"}


# (extra llama-server flags, raise the stack limit). Later entries only matter if
# the earlier ones crash while loading (seen with Spark X2.6: SIGSEGV at start-up).
VARIANTS = [([], False), (["--no-warmup"], False), (["--no-warmup"], True),
            (["--no-warmup", "--ctx-checkpoints", "0", "--no-cache-idle-slots"], True),
            (["--no-warmup", "--skip-chat-parsing"], True), (["--no-warmup", "-lv", "5"], True)]


def big_stack():
    hard = resource.getrlimit(resource.RLIMIT_STACK)[1]
    try:
        resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))
    except Exception:
        pass


SERVER_FLAGS = []


def start_server(path, ctx, d, mon):
    base = [LL + "/llama-server", "-m", path, "-t", "2", "-c", str(ctx), "--parallel", "1",
            "--host", "127.0.0.1", "--port", str(PORT), "--cache-ram", "0", "--jinja"]
    mon.phase = "load"
    last = None
    for i, (extra, stack) in enumerate(VARIANTS):
        t0 = time.time()
        with open(d + "/server.log", "a") as out:
            out.write(f"=== start variant {i}: {extra} big_stack={stack}\n")
            out.flush()
            p = subprocess.Popen(base + SERVER_FLAGS + extra, stdout=out, stderr=subprocess.STDOUT,
                                 preexec_fn=big_stack if stack else None)
        mon.pid = p.pid
        while time.time() - t0 < 900:
            if p.poll() is not None:
                last = p.returncode
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
                    if r.status == 200:
                        if i:
                            log("server needed start variant", i, extra, "big_stack", stack)
                        return p, round(time.time() - t0, 1)
            except Exception:
                pass
            time.sleep(1)
        else:
            p.kill()
            raise RuntimeError("llama-server load timeout")
    raise RuntimeError(f"llama-server exited rc={last} while loading")


def stop(p, mon):
    mon.pid = None
    if p and p.poll() is None:
        p.terminate()
        try:
            p.wait(30)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def games_in(path):
    out = []
    for line in (rd(path) or "").splitlines():
        try:
            out.append(json.loads(line))
        except Exception:
            pass
    return out


def next_game(d, cap, cfg):
    """Which (game, cond) to play next in this phase, or None when it is complete."""
    played = [g for g in games_in(d + "/games.jsonl") if g.get("cap", 0) == cap]
    done = {(g["game"], g["cond"]) for g in played}
    if cap == 0:
        for g in range(cfg["games"]):
            for c in (("state", "history") if g % 4 < 2 else ("history", "state")):
                if (g, c) not in done:
                    return g, c
        return None
    # thinking phases: keep playing until the model wins or fails (draws replay)
    want = cfg["think_decisive"][str(cap)]
    for c in cfg["think_conds"][str(cap)]:
        mine = [g for g in played if g["cond"] == c]
        if sum(g["result"] != "draw" for g in mine) < want and len(mine) < 2 * want:
            return len(mine), c
    return None


class Server:
    proc, ctx = None, None


def run_phase(m, d, path, cap, mon, meta, save, srv):
    ctx = 2048 if cap == 0 else cap + 2048
    failures = 0
    while True:
        cfg = config()
        if cap and cap not in cfg["think_caps"]:
            return
        nxt = next_game(d, cap, cfg)
        if not nxt:
            return
        while os.path.exists(ROOT + "/PAUSE"):
            mon.phase = "paused"
            time.sleep(15)
        hot_guard(mon, m["id"])
        g, cond = nxt
        tag = f"cap{cap}"
        try:
            if srv.proc is None or srv.proc.poll() is not None or srv.ctx != ctx:
                stop(srv.proc, mon)
                srv.proc, load_s = start_server(path, ctx, d, mon)
                srv.ctx = ctx
                meta.setdefault("load_s", load_s)
                save()
                log(m["id"], "server up in", load_s, "s ctx", ctx)
            agent = ttt.Agent(f"http://127.0.0.1:{PORT}", cap, m["style"])
            agent.merge_system = meta.get("merge_system", False)
            if cap:
                chat = agent.chat
                agent.chat = lambda msgs, temp, seed: chat(msgs, cfg["think_temperature"], seed)
            mon.phase = f"{tag}-{cond}"

            def on_move(gm, c, rec):
                ps = proc_stat(srv.proc.pid)
                rec.update(t=round(time.time(), 1), cpu_c=cpu_temp(),
                           rss_mb=round(ps[2]) if ps else None, swap_mb=round(ps[3]) if ps else None,
                           majflt=ps[1] if ps else None)
                with open(d + "/moves_live.jsonl", "a") as f:
                    f.write(json.dumps(dict(rec, game=gm, cond=c, cap=cap)) + "\n")
                last = rec["attempts"][-1]
                log(m["id"], tag, f"g{gm} move{rec['n']} -> {rec['move']} tries={len(rec['attempts'])}",
                    f"tok={last['gen_n']} forced={last['forced']} {last['wall_s']}s", repr(last["content"][-60:]))

            res = ttt.play_game(agent, g, cond, on_move)
            res["cap"] = cap
            with open(d + "/games.jsonl", "a") as f:
                f.write(json.dumps(res) + "\n")
            meta.setdefault("prompt_tails", {})[tag] = agent.last_prompt_tail
            save()
            first = res["moves"][0]["attempts"][0]["content"][-60:] if res["moves"] else ""
            log(m["id"], tag, f"g{g} {cond} {res['agent_mark']} -> {res['result']} in {res['agent_moves']} ({res['secs']}s)", repr(first))
            failures = 0
        except Exception as e:
            body = e.read().decode(errors="replace")[:300] if hasattr(e, "read") else ""
            failures += 1
            meta["errors"].append(f"cap{cap} g{g} {cond}: {e!r} {body}")
            save()
            log(m["id"], "error", repr(e), body)
            if "system" in body.lower() and not meta.get("merge_system"):
                meta["merge_system"], failures = True, 0
                continue
            stop(srv.proc, mon)
            srv.proc = None
            if failures >= 3:
                raise RuntimeError("gave up after 3 consecutive failures: " + repr(e))
            time.sleep(20)


def run_model(m, mon):
    d = f"{ROOT}/results/{m['id']}"
    os.makedirs(d, exist_ok=True)
    if protocol.is_done(d + "/done", P):
        return
    global LL, SERVER_FLAGS
    SERVER_FLAGS = m.get("server_flags", [])
    LL = bin_for(m)
    os.environ["LD_LIBRARY_PATH"] = LL
    mon.path, mon.phase = d + "/monitor.csv", "idle"
    meta = json.loads(rd(d + "/meta.json") or "{}")
    meta.update(m, protocol=P, started=meta.get("started", time.time()), errors=meta.get("errors", []))

    def save():
        meta["config"] = config()
        with open(d + "/meta.json", "w") as f:
            json.dump(meta, f)

    path, srv = None, Server()
    meta["starts"] = meta.get("starts", 0) + 1
    save()
    try:
        if meta["starts"] > 4:
            raise RuntimeError("runner died repeatedly on this model (likely out of memory)")
        log(m["id"], "download")
        path, size, secs = download(m, mon)
        meta.update(file_bytes=size, download_s=meta.get("download_s") or secs)
        if "bench" not in meta:
            mon.phase = "cooldown"
            meta["cooldown_before_bench"] = cooldown()
            log(m["id"], "llama-bench")
            meta["bench"] = llama_bench(path, d, mon)
            log(m["id"], "bench", meta["bench"])
        save()
        mon.phase = "cooldown"
        cooldown(55, 150)
        for cap in [0] + config()["think_caps"]:
            try:
                run_phase(m, d, path, cap, mon, meta, save, srv)
                log(m["id"], f"phase cap{cap} complete")
            except Exception as e:
                meta.setdefault("failed_phases", []).append(cap)
                meta["errors"].append(f"cap{cap}: {e!r}")
                log(m["id"], f"phase cap{cap} FAILED", repr(e))
                if cap == 0:
                    raise
        meta["status"] = "ok"
    except Exception as e:
        meta["status"] = "failed"
        meta["errors"].append(repr(e))
        log(m["id"], "FAILED", repr(e))
        traceback.print_exc()
    finally:
        stop(srv.proc, mon)
        meta["finished"] = time.time()
        save()
        mon.path = None
        for f in glob.glob(f"{MD}/{m['file']}*"):
            os.remove(f)
        protocol.mark_done(d + "/done", P)
        log(m["id"], "finished, weights deleted:", meta["status"])


def main():
    os.makedirs(MD, exist_ok=True)
    lock = open(ROOT + "/run.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("another run_bench.py is already running")
        return
    lock.write(str(os.getpid()))
    lock.flush()
    subprocess.run("termux-wake-lock", shell=True)
    mon = Monitor()
    mon.start()
    seen = set()
    while True:                      # re-read the list so models can be added mid-run
        models = json.load(open(ROOT + "/models.json"))
        nxt = next((m for m in models if m["id"] not in seen), None)
        if not nxt:
            break
        seen.add(nxt["id"])
        run_model(nxt, mon)
    subprocess.run("termux-wake-unlock", shell=True)
    log("ALL_DONE")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(__doc__)
    main()
