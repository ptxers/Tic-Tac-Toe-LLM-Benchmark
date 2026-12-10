# Run 2026-12_baseline

The first full run of the benchmark: 25 models, December 2026, scale 1 (the protocol in `bench/protocol.json` as published).

| | |
|---|---|
| Results | [`results.csv`](results.csv) - one row per model x device x setting (141 rows) |
| Devices | OnePlus Nord N10 5G phone (6 GB RAM, CPU only, Termux): 77 rows. Tesla M40 24GB desktop PC: 58 rows. GTX 1080 Ti 11GB desktop PC: 6 rows |
| llama.cpp | phone `cda9b4113cd4`, PC `d264076740`; Dory and Dhir use their forks (see `runtime` in the CSV) |
| Scale | 1 |
| Column definitions | [../README.md](../README.md#columns) |

## Snapshot

Score per model and setting (win 1, draw 0.5, loss or forfeit 0). `-` means not run (yet). Rows mix devices: which device
produced each number is in the CSV. Quants are listed because they matter. Sorted by the `think256` score. The table is generated
from `results.csv` with `python analysis/leaderboard.py results/2026-12_baseline/results.csv`.

| Model | Quant | direct | think 256 | think 4096 | direct, no-forfeit | think 256, no-forfeit | think 4096, no-forfeit |
|---|---|---:|---:|---:|---:|---:|---:|
| Ternary Bonsai 2.5 27B (Qwen3.8 base, ternary) | Q2_0 | 0.31 | 1.00 | 1.00 | 0.56 | 1.00 | - |
| Muse Glimmer 30B (dense) | UD-IQ2_XXS | 0.00 | 0.86 | 0.90 | 0.75 | 0.79 | - |
| Inkling 2 Mini (looped MoE, 26B-A3.4B) | UD-Q4_K_M | 0.00 | 0.83 | 1.00 | 0.46 | 0.83 | - |
| Meta Llama 3 8B Instruct | Q3_K_M | 0.46 | 0.58 | 0.75 | 0.48 | 0.62 | 0.75 |
| Qwen4 35B-A3B (MoE, 56B incl. n-gram embeddings) | UD-Q4_K_M | 0.33 | 0.57 | 0.90 | 0.60 | 0.88 | - |
| MiniCPM5 15B-A2.5B (MoE) | Q4_K_M | 0.27 | 0.50 | 1.00 | 0.52 | 0.67 | 1.00 |
| AH-Mechanic 1 4B | Q4_K_M | 0.33 | 0.36 | 0.75 | 0.60 | 0.58 | 0.75 |
| Nemotron Labs Dory 1.0 4B | Q5_K_M | 0.29 | 0.33 | 0.90 | 0.54 | 0.50 | 0.88 |
| LFM2.5 2.6B | Q4_K_M | 0.40 | 0.33 | 0.75 | 0.79 | 0.75 | 0.62 |
| Spark X2.6 4B uncensored | Q4_K_M | 0.06 | 0.33 | 0.75 | 0.44 | 0.58 | 0.75 |
| Nemotron Cascade 14B Thinking (imatrix) | i1-Q4_K_M | 0.00 | 0.27 | 1.00 | 0.60 | 0.42 | - |
| Phi-4 mini | Q4_K_M | 0.23 | 0.25 | 0.00 | 0.48 | 0.46 | 0.50 |
| Lumi 4B | Q4_K_M | 0.27 | 0.17 | 0.75 | 0.56 | 0.58 | 1.00 |
| SOLAR 10.7B Instruct v1.0 | Q4_K_M | 0.15 | 0.17 | 0.00 | 0.65 | 0.54 | 0.50 |
| Qwen3.5 2B | Q4_K_M | 0.48 | 0.12 | 0.30 | 0.54 | 0.58 | 1.00 |
| Dhir 5B-A1.7B | Q4_0 imat | 0.12 | 0.08 | 0.00 | 0.50 | 0.29 | 0.38 |
| DR Tulu 2 4B | Q4_K_M | 0.00 | 0.08 | 1.00 | 0.44 | 0.75 | 0.88 |
| DeepSeek-V4-Pro Qwen3.5 4B heretic | Q4_K_M | 0.06 | 0.08 | 1.00 | 0.52 | 0.62 | 0.88 |
| Nanbeige 4.3 3B | Q4_K_M | 0.17 | 0.08 | - | - | - | - |
| Nemotron 3.5 Bolt E4B | IQ2_M | 0.42 | 0.08 | 1.00 | 0.71 | 0.67 | 1.00 |
| Qwen3.5 4B | Q4_K_M | 0.00 | 0.08 | 0.90 | 0.58 | 0.67 | 1.00 |
| Spark X2.6 4B | Q4_K_M | 0.02 | 0.08 | 0.50 | 0.27 | 0.62 | 1.00 |
| LiquidAI LFM3 1.7B | Q4_K_M | 0.17 | 0.00 | 0.50 | 0.65 | 0.58 | 0.75 |
| Qwen3 4B Instruct 2507 | Q4_K_M | 0.04 | 0.00 | 0.50 | 0.60 | 0.50 | 0.75 |
| DeepSeek R1 Distill Qwen 1.5B | Q4_K_M | 0.00* | 0.00 | 0.50 | 0.50 | 0.50 | 0.75 |

`*` = flagged invalid in the CSV (see `note`). The games behind each cell are few: read the intervals in the CSV, and the caveats in the main
README, before ranking anything.

## Status

- 25 models. Cadence 9B is not included (no GGUF exists and its conversion has not succeeded on the benchmark PC yet).
- Nanbeige 4.3 3B has the phone stages only (direct, 256); its remaining stages are queued on the PC.
- `r1-distill-1.5b` `direct` is flagged invalid: the model answered with the same canned refusal in 70 of 72 replies.
- Llama 3 8B ran on the GTX 1080 Ti. Ternary Bonsai ran on the M40 with the 1080 Ti also visible and the run not pinned to one GPU,
  so its device is labelled that way. Every other PC row is the M40.

## How this run was made

Raw logs from three places were summarised and concatenated: the phone (`phone/results`), the PC (`pc/results_desktop`) and the Dory
run on the PC (`pc/extras/results_dory_m40`, with the `meta.json` that script writes). The inputs that are not in the logs themselves are in
[`inputs/`](inputs):

- `model_notes.json` - caveats and the settings that are invalid;
- `device_map.json` - per-model device overrides for the PC results directory (everything else there ran on the Tesla M40);
- `runtime_map.json` - the llama.cpp build for runs whose `meta.json` has none.

```
R=results/2026-12_baseline/inputs
python analysis/summarize.py --source phone/results="OnePlus Nord N10 5G phone (6 GB RAM, CPU only, Termux)" \
    --notes $R/model_notes.json --runtime-map $R/runtime_map.json --out phone.csv --verify
python analysis/summarize.py --source pc/results_desktop="NVIDIA Tesla M40 24GB (desktop PC)" --device-map $R/device_map.json \
    --notes $R/model_notes.json --runtime-map $R/runtime_map.json --out pc.csv --verify
python analysis/summarize.py --source pc/extras="NVIDIA Tesla M40 24GB (desktop PC)" \
    --notes $R/model_notes.json --runtime-map $R/runtime_map.json --out dory.csv --verify
```

The Dory step expects a `dory-4b` folder: copy `results_dory_m40` to `extras/dory-4b` first. The three CSVs were then concatenated and sorted
by model, device and setting into `results.csv`.
