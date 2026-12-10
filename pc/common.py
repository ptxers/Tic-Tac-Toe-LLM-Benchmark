"""Shared helpers for the PC runner: build llama.cpp with CUDA, download weights, start llama-server, GPU stats.

The CUDA architectures to build for come from the TTT_CUDA_ARCHS environment variable (default "52;61":
Maxwell, e.g. Tesla M40, and Pascal, e.g. GTX 1080 Ti). Set it to match your card, e.g. "86" for an RTX 30-series."""
import os, platform, re, shutil, subprocess, sys, time, urllib.request

import urllib.error, urllib.request as _ur


class _LocalNoProxy(_ur.ProxyHandler):
    """Never send requests for this PC (the llama-server) through a system or environment proxy."""
    def proxy_open(self, req, proxy, type):
        if req.host.split(":")[0] in ("127.0.0.1", "localhost", "[::1]"):
            return None
        return super().proxy_open(req, proxy, type)


_ur.install_opener(_ur.build_opener(_LocalNoProxy(_ur.getproxies())))

HERE = os.path.dirname(os.path.abspath(__file__))
EXE = ".exe" if platform.system() == "Windows" else ""
PORT = 8765


def run(cmd, **kw):
    print("$", " ".join(map(str, cmd)), flush=True)
    return subprocess.run(cmd, **kw)


def need(tool, hint=""):
    if not shutil.which(tool):
        sys.exit(f"'{tool}' was not found on PATH. {hint}Install it and run this again.")


def gpu_info():
    if not shutil.which("nvidia-smi"):
        sys.exit("nvidia-smi not found: install the NVIDIA driver first.")
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    print("GPUs:", out, flush=True)
    return out


def gpu_stats(index=None):
    try:
        cmd = ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,memory.used,utilization.gpu",
               "--format=csv,noheader,nounits"]
        if index is not None:
            cmd += ["-i", str(index)]
        o = subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout
        t, p, m, u = [x.strip() for x in o.splitlines()[0].split(",")]
        return {"gpu_c": float(t), "gpu_w": float(p), "gpu_mem_mb": float(m), "gpu_util": float(u)}
    except Exception:
        return {}


def gpu_guard(index=None, hot=85.0, cool=75.0):
    """Pause while the GPU is too hot (useful for passively cooled datacenter cards such as the Tesla M40)."""
    s = gpu_stats(index)
    if s.get("gpu_c", 0) >= hot:
        print(f"GPU at {s['gpu_c']} C, pausing until {cool} C", flush=True)
        while gpu_stats(index).get("gpu_c", 0) > cool:
            time.sleep(15)


def gpu_index(arg):
    """Accept an nvidia-smi index, or a name fragment such as "M40" or "1080 Ti"."""
    if arg is None:
        return None
    if str(arg).strip().isdigit():
        return int(arg)
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout
    hits = [l.split(",", 1) for l in out.splitlines() if str(arg).lower() in l.lower()]
    if len(hits) != 1:
        sys.exit(f"--gpu {arg!r} matches {len(hits)} GPUs; nvidia-smi shows:\n{out}")
    return int(hits[0][0])


def gpu_name(index=None):
    """Marketing name of one GPU as nvidia-smi reports it (the first GPU when index is None)."""
    cmd = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"] + (["-i", str(index)] if index is not None else [])
    out = subprocess.run(cmd, capture_output=True, text=True).stdout.strip().splitlines()
    return out[0].strip() if out else "unknown GPU"


def gpu_free_gb(index=None):
    cmd = ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"] + (["-i", str(index)] if index is not None else [])
    out = subprocess.run(cmd, capture_output=True, text=True).stdout.split()
    return float(out[0]) / 1024 if out else 0.0


def ram_free_gb():
    """Available system RAM in GB. No ctypes needed (it is broken in some conda installs): PowerShell, then wmic, then a guess."""
    if platform.system() == "Windows":
        for cmd in (["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory"],
                    ["wmic", "OS", "get", "FreePhysicalMemory", "/value"]):
            try:
                out = subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout
                kb = [int(t) for t in re.findall(r"\d+", out)]
                if kb:
                    return kb[-1] / 2**20
            except Exception:
                pass
        print("could not read free RAM; assuming 16 GB (set --max-model-gb to override the pick)", flush=True)
        return 16.0
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 2**20
    return 0.0


def hf_files(repo):
    """{filename: bytes} for every file in a Hugging Face repo (top level and one folder deep)."""
    import json
    out = {}

    def walk(path):
        url = f"https://huggingface.co/api/models/{repo}/tree/main" + (f"/{path}" if path else "")
        req = urllib.request.Request(url, headers=hf_headers())
        for e in json.load(urllib.request.urlopen(req, timeout=60)):
            if e["type"] == "file":
                out[e["path"]] = (e.get("lfs") or {}).get("size") or e.get("size") or 0
            elif e["type"] == "directory" and not path:
                walk(e["path"])
    walk("")
    return out


def find_vcvars():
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


def _ninja_ok():
    n = shutil.which("ninja")
    return bool(n) and subprocess.run([n, "--version"], capture_output=True).returncode == 0


def find_server(src):
    for cand in (os.path.join(src, "build", "bin", "llama-server" + EXE),
                 os.path.join(src, "build", "bin", "Release", "llama-server" + EXE)):
        if os.path.exists(cand):
            return cand
    return None


def git_head(src):
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=src, capture_output=True, text=True)
    return r.stdout.strip()


def build_llama(src, repo, ref, targets=("llama-server", "llama-quantize")):
    """Clone `repo` at `ref` into src and build `targets` for the CUDA architectures in TTT_CUDA_ARCHS (default 52;61)."""
    need("git"); need("cmake")
    if not shutil.which("nvcc"):
        sys.exit("nvcc (CUDA toolkit) not found. Install a CUDA toolkit that supports your card (Maxwell cards such as the Tesla M40 need CUDA 12.x, not 13) and re-run.")
    if not os.path.isdir(os.path.join(src, ".git")):
        os.makedirs(src, exist_ok=True)
        run(["git", "init", "-q", src], check=True)
        run(["git", "remote", "add", "origin", repo], cwd=src, check=True)
    have = len(ref) == 40 and subprocess.run(["git", "cat-file", "-e", ref + "^{commit}"], cwd=src,
                                             capture_output=True).returncode == 0
    for attempt in range(1, 9):
        if have:
            break
        r = run(["git", "-c", "http.postBuffer=524288000", "-c", "http.version=HTTP/1.1",
                 "fetch", "--depth", "1", "origin", ref], cwd=src)
        have = r.returncode == 0
        if not have:
            print(f"git fetch failed (attempt {attempt}/8), retrying in {5 * attempt}s", flush=True)
            time.sleep(5 * attempt)
    if not have:
        sys.exit("git fetch kept failing (network). Try again later.")
    target = ref if len(ref) == 40 and subprocess.run(["git", "cat-file", "-e", ref + "^{commit}"], cwd=src,
                                                      capture_output=True).returncode == 0 else "FETCH_HEAD"
    run(["git", "checkout", "-q", "--detach", target], cwd=src, check=True)
    bld = os.path.join(src, "build")
    if os.path.isdir(bld):
        shutil.rmtree(bld, ignore_errors=True)
    if not _ninja_ok():
        run([sys.executable, "-m", "pip", "install", "--upgrade", "--force-reinstall", "ninja"], check=True)
        if not _ninja_ok():
            os.environ["PATH"] = os.path.join(os.path.dirname(sys.executable), "Scripts") + os.pathsep + os.environ["PATH"]
        if not _ninja_ok():
            sys.exit("could not get a working ninja; run:  python -m pip install --force-reinstall ninja")
    cfg = ["cmake", "-S", src, "-B", bld, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=ON",
           "-DCMAKE_CUDA_ARCHITECTURES=" + os.environ.get("TTT_CUDA_ARCHS", "52;61"), "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_TESTS=OFF",
           "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF",
           "-DLLAMA_BUILD_WEBUI=OFF", "-DLLAMA_USE_PREBUILT_WEBUI=OFF"]
    build_cmd = ["cmake", "--build", bld, "--target", *targets, "-j"]
    if platform.system() == "Windows":
        nvcc = shutil.which("nvcc").replace("\\", "/")
        cfg += ["-DCMAKE_C_COMPILER=cl", "-DCMAKE_CXX_COMPILER=cl", f"-DCMAKE_CUDA_COMPILER={nvcc}"]
        extra = os.path.join(os.path.dirname(sys.executable), "Scripts")
        q = lambda c: f'"{c}"' if (" " in c or ";" in c) else c
        lines = f'@echo off\r\ncall "{find_vcvars()}" || exit /b 1\r\nset "PATH={extra};%PATH%"\r\n'
        lines += " ".join(map(q, cfg)) + " || exit /b 1\r\n" + " ".join(map(q, build_cmd)) + " || exit /b 1\r\n"
        bat = os.path.join(HERE, "_build_llama.bat")
        open(bat, "w").write(lines)
        run(["cmd", "/c", bat], check=True)
    else:
        run(cfg, check=True)
        run(build_cmd, check=True)
    srv = find_server(src)
    if not srv:
        sys.exit("build finished but llama-server was not found under " + bld)
    return srv


def hf_headers():
    tok = os.environ.get("HF_TOKEN")
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def download(repo, file, path):
    url = f"https://huggingface.co/{repo}/resolve/main/{file}"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    size = 0
    try:                                   # the repo listing's size is authoritative; a HEAD through the CDN redirect has been wrong
        size = hf_files(repo).get(file, 0)
    except Exception as e:
        print("could not read the file size from the HF API:", e, flush=True)
    if not size:
        req = urllib.request.Request(url, method="HEAD", headers=hf_headers())
        size = int(urllib.request.urlopen(req).headers["Content-Length"])
    if os.path.exists(path) and os.path.getsize(path) > size:
        print(f"{file}: local file is bigger than the expected {size} bytes, starting again", flush=True)
        os.remove(path)
    if os.path.exists(path) and os.path.getsize(path) == size:
        return path
    if os.path.exists(path):
        print(f"{file}: incomplete ({os.path.getsize(path) / 1e9:.2f} of {size / 1e9:.2f} GB), resuming", flush=True)
    print(f"downloading {file} ({size / 1e9:.2f} GB) from {repo}", flush=True)
    for _ in range(10):
        have = os.path.getsize(path) if os.path.exists(path) else 0
        if have == size:
            return path
        r = urllib.request.Request(url, headers=dict(hf_headers(), **({"Range": f"bytes={have}-"} if have else {})))
        try:
            with urllib.request.urlopen(r, timeout=60) as resp, open(path, "ab" if have else "wb") as f:
                while True:
                    b = resp.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
        except Exception as e:
            print("download hiccup, retrying:", e, flush=True)
            time.sleep(5)
    if not os.path.exists(path) or os.path.getsize(path) != size:
        sys.exit(f"download of {file} failed or size mismatch")
    return path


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


def start_server(server, model, ctx, log_path, extra=(), port=PORT, threads=4, ngl="99"):
    """ngl=None leaves GPU/CPU placement to llama.cpp's --fit (default on), which spills MoE experts to RAM."""
    cmd = [server, "-m", model, "-c", str(ctx), *(["-ngl", str(ngl)] if ngl is not None else []),
           "-t", str(threads), "--parallel", "1",
           "--host", "127.0.0.1", "--port", str(port), "--cache-ram", "0", "--jinja", *extra]
    if port_in_use(port):
        raise RuntimeError(f"port {port} is already in use by another program (often a leftover llama-server: "
                           f"run  taskkill /F /IM llama-server.exe  and retry)")
    print("$", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=open(log_path, "a"), stderr=subprocess.STDOUT, cwd=os.path.dirname(server))
    t0, err = time.time(), None
    while time.time() - t0 < 900:
        if p.poll() is not None:
            raise RuntimeError(f"llama-server exited rc={p.returncode} while loading; see {log_path}")
        ok, err = _server_ready(port)
        if ok:
            return p, round(time.time() - t0, 1)
        time.sleep(2)
    p.kill()
    raise RuntimeError(f"llama-server did not become ready in 15 minutes (last error: {err!r}); see " + log_path)


def stop(p):
    if p and p.poll() is None:
        p.terminate()
        try:
            p.wait(30)
        except Exception:
            p.kill()
