# PC runner (NVIDIA GPU, Windows or Linux)

`desktop_bench.py` plays the whole benchmark for each model in `desktop_models.json`: it builds llama.cpp, downloads the GGUF,
starts `llama-server`, plays every phase, writes the logs and deletes the weights. It is resumable at the game level.

## Requirements

- Python 3.8 or newer (standard library only; `huggingface_hub` is installed on demand for models that must be converted).
- git, cmake, an NVIDIA driver (`nvidia-smi` on the PATH), the CUDA toolkit (`nvcc` on the PATH) and a C++ compiler. On Windows install
  "Build Tools for Visual Studio" with the "Desktop development with C++" workload; the script finds it with `vswhere`.
- **Maxwell cards (Tesla M40, GTX 9xx) need CUDA 12.x**: CUDA 13 dropped them.
- Disk: weights are deleted after each model, so you need room for the largest model you run (the biggest quant used is 35 GB).
- `HF_TOKEN` (environment variable) for any login-gated Hugging Face repo.

## Usage

```
python desktop_bench.py                                  # all non-optional models, all of their phases
python desktop_bench.py --models lfm3-1.7b llama3-8b-q3  # chosen ids from desktop_models.json
python desktop_bench.py --phases direct nofail           # only some phases
python desktop_bench.py --probe                          # load each model, print its thinking style and prompt tail, play nothing
python desktop_bench.py --gpu "1080 Ti" --port 8769      # pin a card (index or name fragment); different port per copy
```

| Flag | Meaning |
|---|---|
| `--models ID...` | Ids from `desktop_models.json`. Default: every entry that is not `"optional": true`. |
| `--phases P...` | `direct think256 think4096 nofail nofail256 nofail4096`. Default: the model's own `phases` list, else all six. |
| `--gpu X` | A GPU index, or a name fragment such as `"M40"` or `"1080 Ti"`. Sets `CUDA_VISIBLE_DEVICES`, so the model only sees that card. |
| `--port N` | Port for `llama-server` (the next free port is used if it is taken). |
| `--server PATH` | Use this `llama-server` instead of building one. Needs a recent llama.cpp (some newer architectures need master). |
| `--llama-ref REF` | llama.cpp branch, tag or commit to build (default `master`). |
| `--ram-offload` | Let layers that do not fit in VRAM run from system RAM (`--fit`). Works for any model, much slower for dense ones. |
| `--max-model-gb N` | Never pick a quant bigger than N GB. |
| `--scale X` | Multiply every game count by X (default 1 = the published protocol). Counts live in `../bench/protocol.json`; see the top-level README. |
| `--keep` | Keep the weights after a model finishes. |
| `--out`, `--models-dir` | Where results and weights go (default: next to the script). |

## Phases

| Phase | Games | Output file |
|---|---|---|
| `direct` | 12 games x (state, history) | `games.jsonl` (cap 0) |
| `think256` | until 6 decisive per condition | `games.jsonl` (cap 256) |
| `think4096` | state only, until 4 decisive | `games.jsonl` (cap 4096) |
| `nofail` | the 24 direct games, grammar-constrained | `nofail.jsonl` |
| `nofail256` | games 0-5 x (state, history) | `nofail_think.jsonl` (cap 256) |
| `nofail4096` | games 0-3, state | `nofail_think.jsonl` (cap 4096) |

Results: `results_desktop/<id>/{games,nofail,nofail_think}.jsonl`, `meta.json` (hardware, GPU name, llama.cpp commit, quant, file, detected thinking style, prompt tail),
`server.log`, and an empty `done` file once every phase of the model has finished. A model with a `done` file is skipped.

## The model catalog (`desktop_models.json`)

| Field | Meaning |
|---|---|
| `id`, `name`, `source` | Identifiers; `source` is the original (non-GGUF) model repo. |
| `gguf_repo`, `file`, `quant` | Download this exact file. |
| `quants` | A ladder instead of `file`: the largest quant that fits free VRAM (plus free RAM for MoE) is picked, **and then kept for that model forever**. |
| `style` | `auto` (detect from the chat template), `tags`, `gemma`, `prompt` or `spark`. |
| `offload` | `moe` lets experts spill to system RAM; `none` keeps everything in VRAM. |
| `phases` | Default phases for the model. |
| `effort`, `system_extra` | Per-model template tweaks (reasoning effort; an extra system line such as `Reasoning strength: low`). |
| `server_flags`, `template_file` | Extra `llama-server` flags; a bundled chat template (`solar.jinja`) for GGUFs that lack one. |
| `convert_from` | No GGUF exists: download the safetensors, convert to bf16, quantize to `quant`, delete the big files (needs about 40 GB free). |
| `group`, `optional` | `phone_4096` marks the models whose only PC phase is the 4096-token no-forfeit one; optional entries are not run by default. |

## Notes

- **Two GPUs:** run one copy per GPU with different `--gpu` and `--port`; a lock file makes sure only one copy builds llama.cpp.
- **Thermal guard:** the script pauses between games while the selected GPU is at 85 C or more and resumes at 75 C (the Tesla M40 is passively cooled).
- **Troubleshooting:** a stale `llama-server` can hold a port: on Windows `taskkill /F /IM llama-server.exe`. A broken `_ctypes` in a conda
  Python only matters for model conversion (reinstall Python in that environment).
- **`extras/dory_m40.py`:** Nemotron Dory needs NVIDIA's llama.cpp fork (a separate build, commit `98a74c97ea`). The script builds it, downloads the Q5_K_M GGUF and plays the 4096-token
  stage, or with `--nofail` the no-forfeit 4096 stage.
