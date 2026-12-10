#!/usr/bin/env python3
"""Build the two third-party llama.cpp forks that Dory and Dhir need (stock llama.cpp could not run them when this
benchmark was made). Output: forks/<key>/build/bin, which models.json points at through its "bin" key.

  python3 forks.py            # both
  python3 forks.py dory       # one
"""
import os, subprocess, sys

ROOT = os.environ.get("TTT_ROOT", os.path.dirname(os.path.abspath(__file__)))
FORKS = {
    "dory": ("https://github.com/brianchmielNV/llama.cpp.git", "98a74c97ea09ac72f6ceda1559808fc0a2f447ce"),
    "dhir": ("https://github.com/zenteiq-research/llama.cpp.git", "dhir-support"),
}


def sh(cmd):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True).returncode


def build(key):
    url, ref = FORKS[key]
    d = f"{ROOT}/forks/{key}"
    os.makedirs(d, exist_ok=True)
    bins = d + "/build/bin"
    if os.path.exists(bins + "/llama-server") and os.path.exists(bins + "/llama-bench"):
        print(key, "already built")
        return True
    if not os.path.exists(d + "/.git") and sh(f"git init -q {d} && git -C {d} remote add origin {url}"):
        return False
    if sh(f"git -C {d} fetch -q --depth 1 origin {ref} && git -C {d} checkout -q --detach FETCH_HEAD"):
        return False
    cfg = (f"cmake -S {d} -B {d}/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF "
           "-DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF")
    if sh(cfg):
        return False
    return any(sh(f"cmake --build {d}/build -j {j} --target llama-server llama-bench") == 0 for j in (4, 2))


if __name__ == "__main__":
    keys = sys.argv[1:] or list(FORKS)
    bad = [k for k in keys if not build(k)]
    sys.exit(f"build failed for: {', '.join(bad)}" if bad else 0)
