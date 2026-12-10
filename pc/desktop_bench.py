#!/usr/bin/env python3
"""Tic Tac Toe LLM benchmark on a desktop NVIDIA GPU (Windows or Linux). Developed on a Tesla M40 and a GTX 1080 Ti.

Same protocol, prompts, opponent seeds and result format as the phone runs, per model:
  direct      12 games x 2 conditions (board-only "state" and "history"), thinking skipped
  think256    thinking capped at 256 tokens; until 6 decisive games per condition (state, history)
  think4096   thinking capped at 4096 tokens; until 4 decisive games (state only)
  nofail      the direct games again, but a grammar only allows empty squares (no forfeits possible)
  nofail256   capped thinking at 256 (6 games x state, history), then a grammar-forced legal answer
  nofail4096  same at 4096 (4 games x state)
Results: results_desktop/<id>/{games,nofail,nofail_think}.jsonl, meta.json, done. Everything resumes.

  python desktop_bench.py                      # solar-10.7b, minicpm5-15b-a2.5b, cadence-9b, all phases
  python desktop_bench.py --models cadence-9b  # one model
  python desktop_bench.py --models llama3-8b-q4 --phases direct nofail   # the optional extra
  python desktop_bench.py --probe              # load each model, print its chat-template tail, play nothing
Needs: Python 3, git, cmake, a C++ toolchain (Visual Studio Build Tools on Windows), the CUDA toolkit, the NVIDIA driver.
The first run builds llama.cpp (master) for the CUDA architectures in TTT_CUDA_ARCHS (default "52;61");
set HF_TOKEN if a repo needs a login.

Two cards? Run two copies at once, one per card, with different models and ports:
  python desktop_bench.py --gpu 0 --port 8765 --models minicpm5-15b-a2.5b cadence-9b
  python desktop_bench.py --gpu 1 --port 8766 --models solar-10.7b          (index as shown by nvidia-smi)
"""
import argparse, json, os, platform, re, shutil, subprocess, sys, time, traceback, urllib.error, urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench"))
import common, legal, protocol, ttt

HERE = common.HERE
LLAMA_REPO = "https://github.com/ggml-org/llama.cpp.git"
ALL_PHASES = ["direct", "think256", "think4096", "nofail", "nofail256", "nofail4096"]
CFG = protocol.load()           # game counts: bench/protocol.json, rescaled by --scale or TTT_SCALE


def log(*a):
    print(time.strftime("[%m-%d %H:%M:%S] ") + " ".join(str(x) for x in a), flush=True)


def games_in(path):
    out = []
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                out.append(json.loads(line))
    return out


def append(path, rec):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def next_game(path, cap):
    """Same scheduling as the phone harness: (game, cond) to play next in this phase, or None."""
    played = [g for g in games_in(path) if g.get("cap", 0) == cap]
    done = {(g["game"], g["cond"]) for g in played}
    if cap == 0:
        for g in range(CFG["games"]):
            for c in (("state", "history") if g % 4 < 2 else ("history", "state")):
                if (g, c) not in done:
                    return g, c
        return None
    want = CFG["decisive"][cap]
    for c in CFG["conds"][cap]:
        mine = [g for g in played if g["cond"] == c]
        if sum(g["result"] != "draw" for g in mine) < want and len(mine) < 2 * want:
            return len(mine), c
    return None


class Tuning:
    """Per-model template adaptations, recorded in meta.json: reasoning effort and an extra system line."""
    effort = None
    system_extra = None

    def prompt_for(self, messages):
        if self.system_extra and messages and messages[0]["role"] == "system":
            messages = [dict(messages[0], content=messages[0]["content"] + "\n" + self.system_extra)] + list(messages[1:])
        return super().prompt_for(messages)

    def post(self, path, body):
        if self.effort and path == "/apply-template":
            kw = body.get("chat_template_kwargs") or {}
            if "reasoning_effort" in kw:
                kw["reasoning_effort"] = self.effort
        return super().post(path, body)


def make_agent(base, cx, cap):
    cls = type("Tuned" + base.__name__, (Tuning, base), {})
    a = cls(f"http://127.0.0.1:{cx.args.port}", cap, cx.style)
    a.merge_system = cx.meta.get("merge_system", False)
    a.effort, a.system_extra = cx.m.get("effort"), cx.m.get("system_extra")
    return a


class Ctx:
    """Everything one model needs: server binary, weights, running server, metadata."""
    def __init__(self, m, args, server, llama_commit, gpu):
        self.m, self.args, self.server = m, args, server
        self.dir = os.path.join(args.out, m["id"])
        os.makedirs(self.dir, exist_ok=True)
        self.meta_path = os.path.join(self.dir, "meta.json")
        self.meta = json.load(open(self.meta_path)) if os.path.exists(self.meta_path) else {}
        self.meta.update(m, protocol=CFG, hardware=f"{common.gpu_name(args.gpu)} (llama.cpp CUDA, desktop)", gpu_name=common.gpu_name(args.gpu), gpu=gpu, llama_commit=llama_commit,
                         errors=self.meta.get("errors", []))
        self.proc = self.srv_ctx = None
        self.model_path = None
        self.weight_paths = []
        self.ngl = None if (m.get("offload") == "moe" or args.ram_offload) else "99"
        self.template_file = None
        self.style = m["style"] if m["style"] != "auto" else self.meta.get("style_detected")

    def save(self):
        json.dump(self.meta, open(self.meta_path, "w"), indent=1)

    def ensure_server(self, ctx):
        if self.proc and self.proc.poll() is None and self.srv_ctx == ctx:
            return
        common.stop(self.proc)
        extra = list(self.m.get("server_flags", []))
        if self.template_file:
            extra += ["--chat-template-file", self.template_file]
        self.proc, load_s = common.start_server(self.server, self.model_path, ctx, os.path.join(self.dir, "server.log"),
                                                extra, self.args.port, ngl=self.ngl)
        self.srv_ctx = ctx
        self.meta.setdefault("load_s", load_s)
        if self.style is None or not self.meta.get("template_checked"):
            self.inspect_template(ctx)
        log(self.m["id"], "server up in", load_s, "s ctx", ctx, "style", self.style)

    def inspect_template(self, ctx):
        """Detect the thinking style from the model's chat template, or fall back to a bundled template."""
        props = json.load(urllib.request.urlopen(f"http://127.0.0.1:{self.args.port}/props", timeout=30))
        tpl = props.get("chat_template") or ""
        self.meta["template_checked"] = True
        if not tpl.strip() and self.m.get("template_file") and not self.template_file:
            self.template_file = os.path.join(HERE, self.m["template_file"])
            log(self.m["id"], "GGUF has no chat template: using", self.m["template_file"])
            self.meta["template_file_used"] = self.m["template_file"]
            common.stop(self.proc)
            self.proc, _ = common.start_server(self.server, self.model_path, ctx, os.path.join(self.dir, "server.log"),
                                               list(self.m.get("server_flags", [])) + ["--chat-template-file", self.template_file],
                                               self.args.port, ngl=self.ngl)
        if self.style is None:
            self.style = "tags" if "<think>" in tpl else "gemma" if "<channel|>" in tpl else "prompt"
            self.meta["style_detected"] = self.style
        self.meta["template_head"] = tpl[:400]
        self.save()

    def close(self):
        common.stop(self.proc)
        self.proc = None


def pick_quant(m, args):
    """Choose the best quant of a ladder that fits this GPU (and RAM, for MoE models that may spill)."""
    files = common.hf_files(m["gguf_repo"])
    vram = common.gpu_free_gb(args.gpu)
    ram = common.ram_free_gb()
    reserve = m.get("kv_reserve_gb", 1.8)                       # KV cache + compute buffers at ctx 6144
    budget = vram - reserve
    if m.get("offload") == "moe" or args.ram_offload:
        budget += max(0.0, ram - 8.0) * 0.85                      # experts that do not fit stay in RAM (--fit)
    if args.max_model_gb:
        budget = min(budget, args.max_model_gb)
    log(m["id"], f"free VRAM {vram:.1f} GB, free RAM {ram:.1f} GB -> model budget {budget:.1f} GB ({m.get('offload', 'none')} offload)")
    ladder = list(m["quants"])
    try:                                                       # a model that already has results keeps the quant it started with
        prev = json.load(open(os.path.join(args.out, m["id"], "meta.json"), encoding="utf-8")).get("quant")
        started = any(os.path.exists(os.path.join(args.out, m["id"], f)) for f in ("games.jsonl", "nofail.jsonl", "nofail_think.jsonl"))
        if prev and started and prev in ladder:
            log(m["id"], f"already has results at {prev}: keeping that quant")
            ladder = [prev]
            budget = float("inf")
    except (OSError, ValueError):
        pass
    for tag in ladder:
        rx = re.compile(r"(?<![A-Za-z0-9])" + re.escape(tag) + r"(?![A-Za-z0-9])", re.I)
        hit = sorted(f for f in files if f.lower().endswith(".gguf") and rx.search(f)
                     and not re.search(r"mmproj|mtp|dspark|imatrix", f, re.I))
        if not hit:
            log(m["id"], f"  {tag}: not in the repo")
            continue
        gb = sum(files[f] for f in hit) / 1e9
        ok = gb <= budget
        log(m["id"], f"  {tag}: {gb:.1f} GB {'fits' if ok else 'too big'}")
        if ok:
            return tag, hit, gb
    raise RuntimeError(f"no quant fits (budget {budget:.1f} GB). Free some VRAM/RAM, pick a bigger GPU with --gpu, "
                       f"or set a lower --max-model-gb. Close other programs using the GPU and re-run.")


def prepare_weights(cx, args, llama_src):
    m = cx.m
    if m.get("quants"):
        tag, names, gb = pick_quant(m, args)
        cx.meta.update(quant=tag, file_gb=round(gb, 2), files=names)
        cx.save()
        paths = []
        for n in names:
            paths.append(common.download(m["gguf_repo"], n, os.path.join(args.models_dir, m["id"], *n.split("/"))))
        cx.weight_paths = paths
        return paths[0]
    path = os.path.join(args.models_dir, m["file"])
    cx.weight_paths = [path]
    os.makedirs(args.models_dir, exist_ok=True)
    if m.get("gguf_repo"):                        # always checks the size, so a truncated file is resumed
        return common.download(m["gguf_repo"], m["file"], path)
    if os.path.exists(path):
        return path
    if m.get("gguf_repo"):
        return common.download(m["gguf_repo"], m["file"], path)
    return convert_from_hf(m, args, llama_src, path)


def convert_from_hf(m, args, llama_src, out_path):
    """No GGUF published: download the safetensors, convert to bf16 GGUF, quantize to Q4_K_M, delete the big files."""
    log(m["id"], "no GGUF published: converting from", m["convert_from"])
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=True)
    req = os.path.join(llama_src, "requirements", "requirements-convert_hf_to_gguf.txt")
    if os.path.exists(req):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", req], check=True)
    from huggingface_hub import snapshot_download
    snap = os.path.join(args.models_dir, m["id"] + "_hf")
    snapshot_download(m["convert_from"], local_dir=snap, token=os.environ.get("HF_TOKEN"),
                      allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.py", "tokenizer*"])
    bf16 = os.path.join(args.models_dir, m["id"] + "-bf16.gguf")
    conv = os.path.join(llama_src, "convert_hf_to_gguf.py")
    r = subprocess.run([sys.executable, conv, snap, "--outtype", "bf16", "--outfile", bf16])
    if r.returncode:
        sys.exit(f"convert_hf_to_gguf.py failed for {m['id']} (rc {r.returncode}); the model's architecture may be unsupported")
    quant = os.path.join(os.path.dirname(common.find_server(llama_src)), "llama-quantize" + common.EXE)
    r = subprocess.run([quant, bf16, out_path, m["quant"]])
    if r.returncode:
        sys.exit("llama-quantize failed")
    os.remove(bf16)
    shutil.rmtree(snap, ignore_errors=True)
    return out_path


def hook_move(cx, on_move_kind):
    def on_move(*a):
        rec = a[-1]
        rec.update(common.gpu_stats(cx.args.gpu), t=round(time.time(), 1))
        last = rec["attempts"][-1]
        tps = (last.get("gen_n") or 0) / max((last.get("gen_ms") or 0) / 1000, 1e-6)
        log(cx.m["id"], on_move_kind, f"move{rec['n']} -> {rec['move']} tok={last.get('gen_n')} {tps:.1f}tok/s "
            f"forced={last.get('forced')} gpu={rec.get('gpu_c')}C")
    return on_move


def play_with_retries(cx, fn):
    failures = 0
    while True:
        try:
            return fn()
        except Exception as e:
            body = e.read().decode(errors="replace")[:300] if hasattr(e, "read") else ""
            failures += 1
            cx.meta["errors"].append(f"{e!r} {body}")
            cx.save()
            log(cx.m["id"], "error", repr(e), body)
            if "system" in body.lower() and not cx.meta.get("merge_system"):
                cx.meta["merge_system"], failures = True, 0
                continue
            common.stop(cx.proc)
            cx.proc = None
            if failures >= 3:
                raise
            time.sleep(15)


def run_main_phase(cx, cap):
    path = os.path.join(cx.dir, "games.jsonl")
    ctx = 2048 if cap == 0 else cap + 2048
    while True:
        nxt = next_game(path, cap)
        if not nxt:
            return
        g, cond = nxt
        common.gpu_guard(cx.args.gpu)

        def one():
            cx.ensure_server(ctx)
            agent = make_agent(ttt.Agent, cx, cap)
            if cap:
                chat = agent.chat
                agent.chat = lambda msgs, temp, seed: chat(msgs, CFG["think_temperature"], seed)
            res = ttt.play_game(agent, g, cond, hook_move(cx, f"cap{cap} g{g} {cond}"))
            res["cap"] = cap
            cx.meta.setdefault("prompt_tails", {})[f"cap{cap}"] = agent.last_prompt_tail
            return res
        res = play_with_retries(cx, one)
        append(path, res)
        cx.save()
        log(cx.m["id"], f"cap{cap} g{g} {cond} {res['agent_mark']} -> {res['result']} in {res['agent_moves']} ({res['secs']}s)")


def run_nofail_phase(cx, cap):
    """cap 0: the 24 direct games. cap 256 / 4096: capped thinking, then a grammar-forced legal answer."""
    path = os.path.join(cx.dir, "nofail.jsonl" if cap == 0 else "nofail_think.jsonl")
    if cap == 0:
        todo = [(g, c) for g in range(CFG["games"]) for c in (("state", "history") if g % 4 < 2 else ("history", "state"))]
    else:
        todo = [(g, c) for g in range(CFG["nofail_games"][cap]) for c in CFG["conds"][cap]]
    done = {(g.get("cap", 0), g["game"], g["cond"]) for g in games_in(path)}
    ctx = 2048 if cap == 0 else cap + 2048
    for g, cond in todo:
        if (cap, g, cond) in done:
            continue
        common.gpu_guard(cx.args.gpu)

        def one():
            cx.ensure_server(ctx)
            agent = make_agent(legal.LegalAgent if cap == 0 else legal.ThinkLegalAgent, cx, cap)
            return legal.play(agent, g, cond, cap, hook_move(cx, f"nofail{cap} g{g} {cond}"))
        res = play_with_retries(cx, one)
        append(path, res)
        log(cx.m["id"], f"nofail cap{cap} g{g} {cond} {res['agent_mark']} -> {res['result']} ({res['secs']}s)")


PHASE_FN = {"direct": lambda cx: run_main_phase(cx, 0), "think256": lambda cx: run_main_phase(cx, 256),
            "think4096": lambda cx: run_main_phase(cx, 4096), "nofail": lambda cx: run_nofail_phase(cx, 0),
            "nofail256": lambda cx: run_nofail_phase(cx, 256), "nofail4096": lambda cx: run_nofail_phase(cx, 4096)}


def get_server(src, ref):
    """Build llama.cpp once even if two copies of this script start together (the second waits)."""
    lock = src + ".buildlock"
    while True:
        if os.path.exists(lock) and time.time() - os.path.getmtime(lock) < 3 * 3600:
            log("another copy is building llama.cpp, waiting...")
            time.sleep(30)
            continue
        found = common.find_server(src)
        if found:
            return found
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        try:
            return common.build_llama(src, LLAMA_REPO, ref)
        finally:
            os.close(fd)
            os.remove(lock)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", help="ids from desktop_models.json (default: all non-optional)")
    ap.add_argument("--phases", nargs="+", default=None, choices=ALL_PHASES,
                    help="default: each model's own list (the big models skip nofail4096, the slowest and least informative)")
    ap.add_argument("--server", help="existing llama-server (recent llama.cpp master); skips building")
    ap.add_argument("--llama-quantize-dir", help="unused when --server is given; conversion needs a llama.cpp source tree")
    ap.add_argument("--llama-ref", default="master", help="llama.cpp branch, tag or commit to build")
    ap.add_argument("--gpu", default=None, help='GPU index or name fragment as in nvidia-smi, e.g. 1 or "3090" or "1080 Ti"')
    ap.add_argument("--ram-offload", action="store_true",
                    help="let layers that do not fit in VRAM run from system RAM (llama.cpp --fit). Works for any model but is much slower for dense ones")
    ap.add_argument("--max-model-gb", type=float, default=None, help="never pick a quant bigger than this")
    ap.add_argument("--out", default=os.path.join(HERE, "results_desktop"))
    ap.add_argument("--models-dir", default=os.path.join(HERE, "models"))
    ap.add_argument("--port", type=int, default=common.PORT)
    ap.add_argument("--scale", type=float, default=None,
                    help="multiply every game count by this (default 1 = the published protocol; 0.5 = half the games, 2 = double). See bench/protocol.json")
    ap.add_argument("--keep", action="store_true", help="keep the weights after a model is finished")
    ap.add_argument("--probe", action="store_true", help="load each model, print its template tail and a test reply, then stop")
    args = ap.parse_args()
    if args.scale is not None:
        CFG.update(protocol.load(args.scale))
    log("protocol:", json.dumps(CFG))
    args.gpu = common.gpu_index(args.gpu)
    args.port = common.pick_port(args.port)
    if args.gpu is not None:
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"          # same numbering as nvidia-smi
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    catalog = json.load(open(os.path.join(HERE, "desktop_models.json"), encoding="utf-8"))
    ids = args.models or [m["id"] for m in catalog if not m.get("optional")]
    models = [next((m for m in catalog if m["id"] == i), None) or sys.exit(f"unknown model id {i}") for i in ids]
    os.makedirs(args.out, exist_ok=True)
    gpu = common.gpu_info()
    src = os.path.join(HERE, "llama.cpp_stock")
    server = args.server or get_server(src, args.llama_ref)
    commit = common.git_head(src) if os.path.isdir(os.path.join(src, ".git")) else "external build"
    log("llama-server:", server, "commit", commit)
    for m in models:
        d = os.path.join(args.out, m["id"])
        if protocol.is_done(os.path.join(d, "done"), CFG) and not args.probe:
            log(m["id"], "already done")
            continue
        cx = Ctx(m, args, server, commit, gpu)
        try:
            log(m["id"], "preparing weights")
            cx.model_path = prepare_weights(cx, args, src)
            if args.probe:
                cx.ensure_server(2048)
                a = make_agent(ttt.Agent, cx, 256)
                print("STYLE", cx.style, "| prompt tail (thinking on):", repr(a.prompt_for(
                    [{"role": "system", "content": ttt.system_prompt("X")}, {"role": "user", "content": ttt.turn_prompt("." * 9, "X")}])[-200:]))
                continue
            phases = args.phases or m.get("phases", ALL_PHASES)
            for ph in phases:
                log(m["id"], "phase", ph)
                PHASE_FN[ph](cx)
            cx.meta["status"] = "ok"
        except Exception as e:
            cx.meta["status"] = "failed"
            cx.meta["errors"].append(repr(e))
            log(m["id"], "FAILED", repr(e))
            traceback.print_exc()
        finally:
            cx.close()
            cx.meta["finished"] = time.time()
            cx.save()
        if not args.probe:
            if cx.meta["status"] == "ok" and set(args.phases or m.get("phases", ALL_PHASES)) >= set(m.get("phases", ALL_PHASES)):
                protocol.mark_done(os.path.join(d, "done"), CFG)
                if not args.keep:
                    for p in cx.weight_paths:
                        if os.path.exists(p):
                            os.remove(p)
            log(m["id"], "finished:", cx.meta["status"])
    log("ALL_DONE")


if __name__ == "__main__":
    main()
