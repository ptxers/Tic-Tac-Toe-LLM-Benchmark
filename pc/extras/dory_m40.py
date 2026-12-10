#!/usr/bin/env python3
"""Run the Tic Tac Toe 4096-token thinking games for Nemotron Dory 1.0 4B on a Tesla M40.

What it does (each step is skipped if already done, so you can re-run it):
  1. checks nvidia-smi, git, cmake and nvcc
  2. clones NVIDIA's llama.cpp fork (the only one that runs Dory) at the exact commit used
     on the phone, and builds llama-server for the M40 (CUDA arch 52)
  3. downloads the same Q5_K_M model file used on the phone
  4. starts llama-server with every layer on the GPU
  5. plays the benchmark games: 4096-token thinking cap, board-only, the same opponent
     seeds and prompts as the phone runs, until 4 games have a decisive result (draws are
     replayed, at most 8 games), and saves them in results_dory_m40/games.jsonl
Everything is resumable: finished games are skipped.

The M40 is a Maxwell card (compute capability 5.2): it needs a CUDA toolkit older than 13
(12.x works). Use  --server PATH --model PATH  to skip building or downloading.
"""
import argparse, json, os, platform, shutil, subprocess, sys, time, urllib.request

import urllib.error, urllib.request as _ur


class _LocalNoProxy(_ur.ProxyHandler):
    """Never send requests for this PC (the llama-server) through a system or environment proxy."""
    def proxy_open(self, req, proxy, type):
        if req.host.split(":")[0] in ("127.0.0.1", "localhost", "[::1]"):
            return None
        return super().proxy_open(req, proxy, type)


_ur.install_opener(_ur.build_opener(_LocalNoProxy(_ur.getproxies())))

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "bench"))
import ttt

REPO = "https://github.com/brianchmielNV/llama.cpp.git"
REF = "98a74c97ea09ac72f6ceda1559808fc0a2f447ce"
HF_REPO = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF"
HF_FILE = "NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf"
PORT = 8765
EXE = ".exe" if platform.system() == "Windows" else ""


def run(cmd, **kw):
    print("$", " ".join(map(str, cmd)), flush=True)
    return subprocess.run(cmd, **kw)


def need(tool):
    if not shutil.which(tool):
        sys.exit(f"'{tool}' was not found on PATH. Install it and run this again.")


def gpu_info():
    if not shutil.which("nvidia-smi"):
        sys.exit("nvidia-smi not found: install the NVIDIA driver for the M40 first.")
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    print("GPUs:", out)
    return out


def gpu_stats():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,memory.used,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        t, p, m, u = [x.strip() for x in o.splitlines()[0].split(",")]
        return {"gpu_c": float(t), "gpu_w": float(p), "gpu_mem_mb": float(m), "gpu_util": float(u)}
    except Exception:
        return {}


def find_vcvars():
    """Path of vcvars64.bat from any Visual Studio / Build Tools install (Windows only)."""
    pf = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    vw = os.path.join(pf, "Microsoft Visual Studio", "Installer", "vswhere.exe")
    if os.path.exists(vw):
        out = subprocess.run([vw, "-latest", "-products", "*", "-requires",
                              "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                              "-property", "installationPath"], capture_output=True, text=True).stdout.strip()
        if out:
            p = os.path.join(out.splitlines()[0], "VC", "Auxiliary", "Build", "vcvars64.bat")
            if os.path.exists(p):
                return p
    sys.exit("Visual Studio C++ build tools (MSVC) were not found. Install 'Build Tools for Visual Studio' "
             "with the 'Desktop development with C++' workload and re-run.")


def build(src):
    need("git"); need("cmake")
    if not shutil.which("nvcc"):
        sys.exit("nvcc (CUDA toolkit) not found. Install CUDA 12.x (the M40 is not supported by CUDA 13) and re-run.")
    if not os.path.isdir(os.path.join(src, ".git")):
        os.makedirs(src, exist_ok=True)
        run(["git", "init", "-q", src], check=True)
        run(["git", "remote", "add", "origin", REPO], cwd=src, check=True)
    have = subprocess.run(["git", "cat-file", "-e", REF + "^{commit}"], cwd=src, capture_output=True).returncode == 0
    for attempt in range(1, 9):
        if have:
            break
        r = run(["git", "-c", "http.postBuffer=524288000", "-c", "http.version=HTTP/1.1",
                 "fetch", "--depth", "1", "origin", REF], cwd=src)
        have = r.returncode == 0
        if not have:
            print(f"git fetch failed (attempt {attempt}/8), retrying in {5 * attempt}s", flush=True)
            time.sleep(5 * attempt)
    if not have:
        sys.exit("git fetch kept failing (network). Try again later, or download the source zip of commit "
                 f"{REF} from {REPO.removesuffix('.git')}/archive/{REF}.zip, unzip it to "
                 f"{src} and re-run.")
    run(["git", "checkout", "-q", "--detach", REF if have and subprocess.run(["git", "cat-file", "-e", REF + "^{commit}"], cwd=src, capture_output=True).returncode == 0 else "FETCH_HEAD"], cwd=src, check=True)
    bld = os.path.join(src, "build")
    # Ninja does not need the CUDA integration inside Visual Studio (the usual cause of
    # "No CUDA toolset found"), so use it everywhere; on Windows run it inside the MSVC environment.
    if os.path.isdir(bld):
        shutil.rmtree(bld, ignore_errors=True)   # drop a half-configured cache from another generator
    def ninja_ok():
        n = shutil.which("ninja")
        return bool(n) and subprocess.run([n, "--version"], capture_output=True).returncode == 0
    if not ninja_ok():   # a stale ninja.exe shim without its package counts as missing
        run([sys.executable, "-m", "pip", "install", "--upgrade", "--force-reinstall", "ninja"], check=True)
        if not ninja_ok():
            os.environ["PATH"] = os.path.join(os.path.dirname(sys.executable), "Scripts") + os.pathsep + os.environ["PATH"]
        if not ninja_ok():
            sys.exit("could not get a working ninja; run:  python -m pip install --force-reinstall ninja")
    cfg = ["cmake", "-S", src, "-B", bld, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=ON",
           "-DCMAKE_CUDA_ARCHITECTURES=52", "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_TESTS=OFF",
           "-DLLAMA_BUILD_EXAMPLES=OFF",
           "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF"]   # no web UI needed, avoids its asset download
    if platform.system() == "Windows":
        nvcc = shutil.which("nvcc").replace("\\", "/")
        cfg += ["-DCMAKE_C_COMPILER=cl", "-DCMAKE_CXX_COMPILER=cl", f"-DCMAKE_CUDA_COMPILER={nvcc}"]
        vc = find_vcvars()
        # the Python scripts dir that pip put ninja in may not be on PATH yet
        extra = os.path.join(os.path.dirname(sys.executable), "Scripts")
        lines = f'@echo off\r\ncall "{vc}" || exit /b 1\r\nset "PATH={extra};%PATH%"\r\n'
        lines += " ".join(f'"{c}"' if " " in c else c for c in cfg) + " || exit /b 1\r\n"
        lines += f'cmake --build "{bld}" --target llama-server -j || exit /b 1\r\n'
        bat = os.path.join(HERE, "_build_fork.bat")
        open(bat, "w").write(lines)
        run(["cmd", "/c", bat], check=True)
    else:
        run(cfg, check=True)
        run(["cmake", "--build", bld, "--target", "llama-server", "-j"], check=True)
    for cand in (os.path.join(bld, "bin", "llama-server" + EXE), os.path.join(bld, "bin", "Release", "llama-server" + EXE)):
        if os.path.exists(cand):
            return cand
    sys.exit("build finished but llama-server was not found under " + bld)


def download(path):
    url = f"https://huggingface.co/{HF_REPO}/resolve/main/{HF_FILE}"
    req = urllib.request.Request(url, method="HEAD")
    size = int(urllib.request.urlopen(req).headers["Content-Length"])
    have = os.path.getsize(path) if os.path.exists(path) else 0
    if have == size:
        return
    print(f"downloading {HF_FILE} ({size / 1e9:.2f} GB)")
    for _ in range(8):
        have = os.path.getsize(path) if os.path.exists(path) else 0
        if have == size:
            return
        r = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(r, timeout=60) as resp, open(path, "ab" if have else "wb") as f:
                while True:
                    b = resp.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
        except Exception as e:
            print("download hiccup, retrying:", e)
            time.sleep(5)
    if os.path.getsize(path) != size:
        sys.exit("download failed or size mismatch")


def port_in_use(port):
    import socket
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            return True
    except OSError:
        return False


def pick_port(port):
    """First free port from `port` up. On Windows a stale llama-server can share a port with a new one and answer its requests,
    which looks like a server that listens but never becomes ready."""
    for p in range(port, port + 100):
        if not port_in_use(p):
            if p != port:
                print(f"port {port} is already in use (a leftover llama-server? check: netstat -ano | findstr :{port}); using {p}", flush=True)
            return p
    sys.exit("no free port found")


def _server_ready(port):
    """True once the server answers 200 on /health, or (builds that lack /health, which return 404) on /v1/models, /props or /.
    A 503 means the model is still loading."""
    last = None
    for path in ("/health", "/v1/models", "/props", "/"):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=3) as r:
                if r.status == 200:
                    return True, None
        except urllib.error.HTTPError as e:
            last = e
            if e.code == 503:
                return False, e
        except Exception as e:
            return False, e
    return False, last


def start_server(server, model, ctx, log_path):
    global PORT
    PORT = pick_port(PORT)
    cmd = [server, "-m", model, "-c", str(ctx), "-ngl", "99", "-t", "4", "--parallel", "1",
           "--host", "127.0.0.1", "--port", str(PORT), "--cache-ram", "0", "--jinja"]
    print("$", " ".join(cmd))
    p = subprocess.Popen(cmd, stdout=open(log_path, "w"), stderr=subprocess.STDOUT, cwd=os.path.dirname(server))
    t0, err = time.time(), None
    while time.time() - t0 < 600:
        if p.poll() is not None:
            sys.exit("llama-server exited while loading; see " + log_path)
        ok, err = _server_ready(PORT)
        if ok:
            print(f"server up in {time.time() - t0:.0f}s")
            return p
        time.sleep(2)
    p.kill()
    sys.exit(f"server did not become ready in 10 minutes (last error: {err!r}); see " + log_path)


def games_done(path):
    out = []
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                out.append(json.loads(line))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", help="existing llama-server (the NVIDIA fork build); skips cloning and building")
    ap.add_argument("--model", help="existing Dory .gguf; skips downloading")
    ap.add_argument("--cap", type=int, default=4096)
    ap.add_argument("--conds", nargs="+", default=["state"], choices=["state", "history"])
    ap.add_argument("--decisive", type=int, default=4, help="stop after this many wins or losses per condition")
    ap.add_argument("--nofail", action="store_true",
                    help="no-forfeit thinking: think up to --cap tokens, then a grammar-forced legal answer. Plays games 0-3 (state) like the phone queue "
                         "and writes nofail_think.jsonl")
    ap.add_argument("--out", default=os.path.join(HERE, "results_dory_m40"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta_path = os.path.join(a.out, "meta.json")        # lets analysis/summarize.py treat this folder like any other model folder
    if not os.path.exists(meta_path):
        json.dump({"id": "dory-4b", "name": "Nemotron Labs Dory 1.0 4B", "source": "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF",
                   "quant": "Q5_K_M", "runtime": "NVIDIA llama.cpp fork " + REF[:10]}, open(meta_path, "w"), indent=1)
    gpu = gpu_info()
    server = a.server or build(os.path.join(HERE, "llama.cpp_nvidia_fork"))
    model = a.model or os.path.join(HERE, HF_FILE)
    if not a.model:
        download(model)
    proc = start_server(server, model, a.cap + 2048, os.path.join(a.out, "server.log"))
    path = os.path.join(a.out, "games.jsonl")
    try:
        if a.nofail:
            import legal
            npath = os.path.join(a.out, "nofail_think.jsonl")
            for cond in a.conds:
                for g in range(4):
                    if any(r.get("cap") == a.cap and r["game"] == g and r["cond"] == cond for r in games_done(npath)):
                        continue
                    agent = legal.ThinkLegalAgent(f"http://127.0.0.1:{PORT}", a.cap, "tags")

                    def on_move_nf(rec, g=g):
                        rec.update(gpu_stats())
                        last = rec["attempts"][-1]
                        tps = (last.get("gen_n") or 0) / ((last.get("gen_ms") or 1) / 1000)
                        print(f"  nofail game {g + 1} move {rec['n']} -> {rec['move']}  {last.get('gen_n')} tokens, {tps:.1f} tok/s, "
                              f"forced={last.get('forced')}", flush=True)

                    res = legal.play(agent, g, cond, a.cap, on_move_nf)
                    res.update(model_id="dory-4b", quant="Q5_K_M", hardware="Tesla M40 (llama.cpp NVIDIA fork)", gpu=gpu)
                    with open(npath, "a", encoding="utf-8") as f:
                        f.write(json.dumps(res) + "\n")
                    print(f"nofail game {g + 1} {cond}: {res['result']} in {res['agent_moves']} moves ({res['secs']}s)", flush=True)
            return
        for cond in a.conds:
            while True:
                mine = [g for g in games_done(path) if g.get("cap") == a.cap and g["cond"] == cond]
                decisive = sum(g["result"] != "draw" for g in mine)
                if decisive >= a.decisive or len(mine) >= 2 * a.decisive:
                    break
                g = len(mine)
                agent = ttt.Agent(f"http://127.0.0.1:{PORT}", a.cap, "tags")
                chat = agent.chat
                agent.chat = lambda msgs, temp, seed, chat=chat: chat(msgs, 0.6, seed)

                def on_move(gm, c, rec):
                    rec.update(gpu_stats())
                    last = rec["attempts"][-1]
                    tps = (last["gen_n"] or 0) / ((last["gen_ms"] or 1) / 1000)
                    print(f"  game {gm + 1} move {rec['n']} -> {rec['move']}  {last['gen_n']} tokens, "
                          f"{tps:.1f} tok/s, forced={last['forced']}", flush=True)

                res = ttt.play_game(agent, g, cond, on_move)
                res.update(cap=a.cap, model_id="dory-4b", quant="Q5_K_M", hardware="Tesla M40 (llama.cpp NVIDIA fork)", gpu=gpu)
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(res) + "\n")
                print(f"game {g + 1} {cond}: {res['result']} in {res['agent_moves']} moves ({res['secs']}s)", flush=True)
    finally:
        proc.terminate()
    rows = [g for g in games_done(path) if g.get("cap") == a.cap]
    for cond in a.conds:
        r = [g for g in rows if g["cond"] == cond]
        c = {k: sum(g["result"] == k for g in r) for k in ("win", "draw", "loss", "forfeit")}
        print(f"\n{cond}: {len(r)} games {c}")


if __name__ == "__main__":
    main()
