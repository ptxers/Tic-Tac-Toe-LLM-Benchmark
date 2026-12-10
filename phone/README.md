# Phone runner (Termux on Android, CPU only)

The same benchmark protocol as the PC runner, driven by `run_bench.py` (forfeits allowed) and `run_nofail.py` (grammar-constrained).
Published numbers come from a OnePlus Nord N10 5G (6 GB RAM, 2 inference threads).

## Setup

```
pkg install python git cmake clang make curl
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp
cmake -S ~/llama.cpp -B ~/llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build ~/llama.cpp/build -j 4 --target llama-server llama-bench
```

Copy or clone this repository onto the phone (the runner needs the `bench/` and `phone/` folders side by side) and
`cd phone`. By default the runner uses `~/llama.cpp/build/bin`; point `LLAMA_BIN` at another build if you keep it elsewhere.
`TTT_ROOT` moves where models, results and lock files go (default: this folder).

## Running

```
./run_all.sh                          # forks (optional), then run_bench.py, then run_nofail.py; re-run after any crash
python3 -u run_bench.py               # direct + thinking at 256 and 4096 tokens, forfeits allowed
python3 -u run_nofail.py --caps 0 256 # the no-forfeit stages; skip 4096 (see below)
python3 forks.py dory                 # build a third-party llama.cpp fork that a model needs
touch PAUSE                           # pause between games; rm PAUSE to continue
```

Per model `run_bench.py` downloads the GGUF, waits for the CPU to cool, runs `llama-bench` (prefill and decode tokens per second go into
`meta.json`), starts `llama-server` (`-t 2 -c <ctx> --parallel 1 --cache-ram 0 --jinja`), plays the games, then deletes the weights.
It resumes at the game level, and pauses between games when the battery (43 C) or skin (47 C) temperature is high.

Outputs: `results/<id>/{games,nofail,nofail_think}.jsonl, meta.json, monitor.csv` (temperature, frequency and memory samples every 2 s), `done`.

## Things to know

- **Plug the phone in and keep it awake** (`termux-wake-lock` is called for you). Android may still kill Termux; every stage resumes after a restart.
- **The 4096-token stages are very slow on a phone** (tens of minutes per move for a 4B model). For many models they were run on a GPU instead (`pc/run_phone_models_4096.*`).
  Skip them with `--caps 0 256` for `run_nofail.py`, and set `"think_caps": [256]` in a `config.json` next to `run_bench.py` for `run_bench.py`.
- **Memory:** models that do not fit in about 5 GB of free RAM start swapping; the runner records `swap_mb` and major faults. The largest file used is about 4 GB.
- **`models.json`** lists the models and their exact GGUF files (the quant used, one per model). `style` is the thinking style (see the top-level README). Dory and Dhir need
  third-party llama.cpp forks (`bin` points at `forks/<key>/build/bin`; `forks.py` builds them).
- **Scale:** `TTT_SCALE=0.5 ./run_all.sh` (or `run_nofail.py --scale 0.5`) halves every game count; 2 doubles them. The counts are in `../bench/protocol.json`.
- `config.json` (optional) overrides `games`, `think_caps`, `think_temperature`, `think_decisive` and `think_conds`; the defaults are the published protocol.
