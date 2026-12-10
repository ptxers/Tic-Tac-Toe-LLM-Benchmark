# Tic Tac Toe vs a random opponent: a benchmark for small and local LLMs

A language model plays Tic Tac Toe against an opponent that picks a random empty square. The model only has to
win. The benchmark measures how often it does, how often it breaks the rules, and how good its individual moves are,
with and without "thinking", on hardware you can own: a phone (CPU only) and a desktop GPU.

Everything here is plain Python 3 (standard library only) talking to a local [llama.cpp](https://github.com/ggml-org/llama.cpp)
`llama-server`. There are no API keys, no cloud models and no external game engines.

- [How the benchmark works](#how-the-benchmark-works)
- [Repository layout](#repository-layout)
- [Reproduce it on a PC with an NVIDIA GPU](#reproduce-it-on-a-pc-with-an-nvidia-gpu)
- [Reproduce it on a phone (Termux)](#reproduce-it-on-a-phone-termux)
- [Make the benchmark bigger or smaller](#make-the-benchmark-bigger-or-smaller)
- [Benchmark your own model](#benchmark-your-own-model)
- [Turn the raw logs into a results file](#turn-the-raw-logs-into-a-results-file)
- [Results snapshot (December 2026)](#results-snapshot-december-2026)
- [Reading the numbers honestly](#reading-the-numbers-honestly)
- [Faithfulness notes](#faithfulness-notes)

## How the benchmark works

### The game

- 3x3 Tic Tac Toe. The model plays one seat per game and the opponent plays the other.
- **Seats alternate:** game 0 the model is X (moves first), game 1 it is O, game 2 it is X, and so on.
- **The opponent is uniformly random** over empty squares. It is seeded per game (`random.Random(1000 + game)`), so every
  model faces exactly the same opponent moves for the same board positions.
- **The model sees** a system prompt and the current board. Empty squares show their number (1-9):

```
System: You are playing Tic Tac Toe. You are X. Your opponent is O. Get three of your marks in a row, column or
        diagonal, in as few moves as possible, and stop your opponent from doing it first. Empty squares show their
        number (1-9). Reply with only the number of the empty square you choose.
User:   Opponent (O) played 5.            <- only when the opponent has already moved
        Board:
         X | 2 | 3
        ---+---+---
         4 | O | 6
        ---+---+---
         7 | 8 | 9
        You are X. Your move:
```

### Two memory conditions

| Condition | What the model sees on each turn |
|---|---|
| `state` | A fresh chat: the system prompt and the current board only. |
| `history` | One running chat: the earlier boards, its own earlier replies and the opponent's moves stay in context. |

### Replies, retries and forfeits

The reply is read by a deliberately strict parser (`parse_move` in `bench/ttt.py`): a bare digit, `Move: N`,
`\boxed{N}`, or a keyword such as "square 5". A reply that merely redraws the board or lists several digits is not a move.

If the reply is not a legal move (unreadable, or an occupied square) the model is told "Invalid reply" and asked again,
up to **3 attempts per turn** (the first at temperature 0, retries at 0.7). Three failures in a row is a **forfeit**,
which counts as a loss. Forfeits are part of the measurement: a model that cannot follow a one-line instruction should not score well.

### Thinking

How much the model may think before answering is a setting of the benchmark:

| Setting | What happens |
|---|---|
| `direct` | Thinking is switched off (through the chat template or by closing an empty think block). Answer budget: 24 tokens. |
| `think256` / `think4096` | Thinking is allowed, sampled at temperature 0.6, with a hard budget of 256 or 4096 tokens. If the model has not closed its thinking block when the budget runs out, the block is closed for it and the text `Move:` is appended, so it must answer from what it has. The `forced_answer_rate` column says how often that happened. |

The runners work out how to do this for each model from its chat template, one of four `style` values:
`tags` (`<think>...</think>`), `gemma` (thought channel), `prompt` (the model has no native thinking mode, so it is
asked to "think step by step, briefly, then end with 'Move: N'") and `spark` (a hand-transcribed template for one model whose
built-in template crashed the server).

### No-forfeit variants

A second family of settings removes forfeits so that the *quality* of play can be compared on equal terms.
A GBNF grammar restricts the reply to the digit of an **empty** square, so an illegal move is impossible.
With thinking, the model thinks (budgeted as above) and only its final answer is grammar-constrained. These
settings are `nofail_direct`, `nofail_think256` and `nofail_think4096`.

### How many games

| Setting | Games per model |
|---|---|
| `direct`, `nofail_direct` | 12 games x 2 conditions = 24 (the same 24 game seeds and seats in both) |
| `think256` | Games are played until 6 are decisive (win, loss or forfeit) in each condition, draws are replayed, at most 12 per condition. |
| `think4096` | `state` condition only, until 4 decisive games, at most 8. |
| `nofail_think256` | Games 0-5 x 2 conditions = 12 |
| `nofail_think4096` | Games 0-3, `state` only = 4 |

Thinking at 4096 tokens is slow (minutes per move on a phone), which is why those samples are small.

### Metrics

- **score** = (wins + 0.5 x draws) / games. Losses and forfeits count 0. Against a random opponent a strong player wins
  almost every game, so the score is also close to the win rate.
- **Per-move quality** comes from a full minimax solver (`analyse` in `bench/ttt.py`). A move is *optimal* if it keeps
  the best achievable game value (win, draw or loss). `optimal_move_rate` is the share of the model's legal moves that were optimal.
  Because many positions have mostly-optimal moves anyway, `informative_optimal_rate` only counts positions where at least one legal move is *not*
  optimal; `informative_chance_rate` is what a uniformly random legal move would have scored on those same positions (about 0.45).
  `win_taken_rate` and `block_rate` measure whether the model took an available winning move and blocked an opponent's.
- The full column list is in [results/README.md](results/README.md).

## Repository layout

```
bench/       the benchmark itself: game, opponent, prompts, parser, solver (ttt.py) and the no-forfeit grammar agents (legal.py)
pc/          runner for a PC with an NVIDIA GPU: builds llama.cpp, downloads weights, runs every phase (Windows or Linux)
phone/       runner for a phone (Termux on Android): the same protocol on CPU only
bench/protocol.json   every game count in one file (one knob rescales them all)
analysis/    summarize.py (raw logs -> one results CSV) and leaderboard.py (CSV -> Markdown table)
results/     published results, one CSV per batch of models, plus the notes and device maps used to build them
```

## Reproduce it on a PC with an NVIDIA GPU

Needs Python 3.8+, git, cmake, an NVIDIA driver, the CUDA toolkit and a C++ compiler (on Windows: Visual Studio Build Tools
with the "Desktop development with C++" workload). Maxwell cards such as the Tesla M40 need CUDA 12.x, not 13.
Set `HF_TOKEN` if a model repo needs a Hugging Face login.

```
cd pc
python desktop_bench.py --probe --models lfm3-1.7b     # optional: load a model once and print its detected thinking style
python desktop_bench.py --models lfm3-1.7b             # one model, every phase
python desktop_bench.py                                # every non-optional model in desktop_models.json
```

- **First run** clones and builds llama.cpp master (`pc/llama.cpp_stock`). The CUDA architectures to compile for come from
  `TTT_CUDA_ARCHS` (default `52;61`, for Maxwell and Pascal cards; for example `86` for an RTX 30-series).
  You can use your own build with `--server PATH_TO/llama-server`.
- **Phases** are `direct think256 think4096 nofail nofail256 nofail4096`; pick some with `--phases`.
- **Quants:** a model with a `file` entry in `desktop_models.json` uses exactly that GGUF. A model with a `quants` ladder gets
  the largest quant that fits your free VRAM (and RAM for MoE models), and **keeps that quant on every resume**.
- **GPUs:** `--gpu 1` or `--gpu "1080 Ti"` pins a card. With two cards, run one copy per card with different `--port` values.
- **Output:** `pc/results_desktop/<model_id>/{games,nofail,nofail_think}.jsonl, meta.json, done`. Everything resumes: run
  the same command again after an interruption. Weights are deleted when a model finishes (`--keep` to keep them).
- `run_main.bat|sh` and `run_phone_models_4096.bat|sh` are the exact invocations used for the published runs. Run them after
  `cd pc`. See [pc/README.md](pc/README.md) for flags, the quant ladder, big-model notes and troubleshooting.
- `pc/extras/dory_m40.py` is a special case: Dory needs NVIDIA's own llama.cpp fork, which this script builds and uses.

## Reproduce it on a phone (Termux)

Any Android phone that can run Termux and build llama.cpp works. The published phone results come from a OnePlus Nord N10 5G
(6 GB RAM, CPU only, 2 threads). It needs about 5 GB of free storage, a charger and patience.

```
pkg install python git cmake clang make curl
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp
cmake -S ~/llama.cpp -B ~/llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF && cmake --build ~/llama.cpp/build -j 4 --target llama-server llama-bench
cd phone && ./run_all.sh
```

See [phone/README.md](phone/README.md) for details (pausing, thermal guard, forks for Dory and Dhir, which stages are too slow on a phone).

## Make the benchmark bigger or smaller

Every game count lives in `bench/protocol.json`, and **one number rescales all of them**: the scale.

```
python pc/desktop_bench.py --scale 0.5          # half the games everywhere: a quick look
python pc/desktop_bench.py --scale 2            # twice the games: tighter confidence intervals
TTT_SCALE=0.5 ./phone/run_all.sh                # the same knob on the phone (environment variable)
python phone/run_nofail.py --scale 0.5          # or as a flag for the no-forfeit stages
```

| At scale | direct (per condition) | decisive games think256 / think4096 | no-forfeit thinking games 256 / 4096 |
|---|---|---|---|
| 0.5 | 6 | 3 / 2 | 3 / 2 |
| **1 (published)** | **12** | **6 / 4** | **6 / 4** |
| 2 | 24 | 12 / 8 | 12 / 8 |

- Counts are rounded and never go below 1. To change one count only, edit its number in `bench/protocol.json` (or point `TTT_PROTOCOL` at your own copy).
- Games have fixed numbers, opponent seeds and seats, so a small run is a **prefix** of a bigger one. Re-running at a higher scale over the same results
  folder plays only the extra games; at a lower scale you get a subset of what you already have (nothing is deleted, and the analysis counts every game in the log).
- Each model's `meta.json` and `done` marker record the protocol, and the results CSV has a `scale` column. **Only compare rows with the same scale**, and keep
  a different scale in its own results file. Small scales are for smoke tests: a couple of games say very little (see below).

## Benchmark your own model

1. **Quick look at any model you already serve.** Start `llama-server` and run `python bench/ttt.py --url http://127.0.0.1:8080 --cap 0 --games 12`
   (use `--cap 256` for thinking). It writes `games.jsonl`. This quick look samples thinking at temperature 0; the full runners use 0.6.
2. **Full protocol on the PC.** Add an entry to `pc/desktop_models.json` and run it:

```json
{"id": "my-model-7b", "name": "My Model 7B", "source": "org/My-Model-7B",
 "gguf_repo": "someone/My-Model-7B-GGUF", "file": "My-Model-7B-Q4_K_M.gguf", "quant": "Q4_K_M", "style": "auto"}
```

   `style: "auto"` detects the thinking style from the chat template; set `tags`, `gemma`, `prompt` or `spark` to force one.
   For a model with several quants use `"quants": ["Q4_K_M", "Q3_K_M"]` instead of `file`/`quant` (the first that fits is used).
   Then `python pc/desktop_bench.py --models my-model-7b`.
3. **Same on the phone** with an entry in `phone/models.json` (same fields, `file` is required).

Use **the same quant for a model on every device**, and say which quant it was: the published numbers differ visibly between a Q4 and an IQ2 build.

## Turn the raw logs into a results file

```
python analysis/summarize.py --source pc/results_desktop="NVIDIA GTX 1080 Ti 11GB (desktop PC)" \
                             --out results/my-models.csv --verify
python analysis/leaderboard.py results/*.csv
```

`--source DIR=DEVICE` can be repeated for several result folders and devices; `--verify` replays every logged game from its recorded
moves and stops if any recorded result does not match. New batch of models: write a new CSV into `results/`. Do not edit an old one.
Column definitions and the exact command that produced the published file are in [results/README.md](results/README.md).

## Reading the numbers honestly

- **Samples are small.** A direct setting is 24 games; `think4096` is 4 to 8 games. One game moves the score by 0.04 to 0.25, so
  differences of a few hundredths are ties. Use `win_rate_ci95_low/high` in the CSV for the Wilson interval.
- **A weak opponent.** A random opponent can be beaten by a model that plays sensibly, so the benchmark separates "cannot follow the format" from "can play" much better than it separates two strong players.
- **Per-move rates are pooled over positions**, so a model that gets few positions (it wins fast) has fewer moves behind its rate.
- **Quantization is part of the model here.** Bolt (IQ2_M) and Muse (UD-IQ2_XXS) are far more compressed than the Q4 models.
- **Hardware should not change the score** (same prompts, seeds and sampling settings), but GPU and CPU kernels give slightly different numerics, so thinking runs are not bit-for-bit reproducible. Speed differs a lot between devices and is not reported as a benchmark result.

