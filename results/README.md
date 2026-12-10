# Results

Each benchmark run lives in its own folder here, named `YYYY-MM_short-name`. Nothing in an old run folder is ever edited, so every number
stays tied to the run that produced it.

## Runs

| Run | What | Models | Rows | Scale |
|---|---|---:|---:|---:|
| [2026-12_baseline](2026-12_baseline/README.md) | First full run: phone plus desktop GPUs | 25 | 141 | 1 |

Compare runs side by side with `python analysis/leaderboard.py results/*/results.csv`. Only compare rows with the same `scale`.

## Add a new run

1. Run the benchmark (see the main README) and keep the raw logs.
2. Make `results/<YYYY-MM_name>/` with, inside it:
   - `results.csv`, made by `analysis/summarize.py` (use `--verify`);
   - `inputs/` with the notes, device map and runtime map JSON files you passed to it (leave out the ones you did not need);
   - `README.md` saying which models, devices and scale, the leaderboard table, caveats, and the command you ran.
3. Add a row to the table above.

Use the baseline folder as the template. `python analysis/leaderboard.py results/<run>/results.csv` prints the table for the run README.

## Columns

| Column | Meaning |
|---|---|
| `model_id`, `model_name`, `source_repo` | The model (`source_repo` is the original model, not the GGUF repo). |
| `quant` | The GGUF quant that was benchmarked. |
| `device` | The hardware that produced the row. A model can appear on several devices (for example phone for the main stages, a GPU for the slow 4096-token stage). |
| `runtime` | The llama.cpp build used. |
| `setting` | `direct`, `think256`, `think4096` (forfeits allowed) and `nofail_direct`, `nofail_think256`, `nofail_think4096` (grammar-constrained, no forfeits). |
| `scale` | The protocol scale the run used (1 = the published protocol, see `bench/protocol.json`). Compare rows only at the same scale. |
| `valid` | `no` if the setting is known to be invalid (see `note`). Keep these rows out of comparisons. |
| `games`, `wins`, `draws`, `losses`, `forfeits` | Game counts. Forfeits and losses both score 0. |
| `score` | (wins + 0.5 x draws) / games. |
| `win_rate`, `win_rate_ci95_low`, `win_rate_ci95_high` | Win share with a Wilson 95% interval. |
| `forfeit_rate` | Share of games ended by three illegal replies in a row (always 0 for `nofail_*`). |
| `mean_moves_to_win` | Average number of the model's own moves in games it won (3 is the minimum). |
| `agent_moves`, `optimal_move_rate` | Legal moves played, and the share that kept the best achievable game value (minimax). |
| `informative_moves`, `informative_optimal_rate`, `informative_chance_rate` | The same restricted to positions where some legal move is not optimal, and the rate a random legal move would reach there. |
| `win_taken_rate`, `block_rate` | Share of available winning moves taken, and of needed blocks made. |
| `forced_answer_rate` | Thinking settings only: share of replies where the token budget ran out and the answer was forced. |
| `mean_tokens_per_reply`, `mean_sec_per_game` | Generated tokens per reply and wall seconds per game (device dependent). |
| `score_state`, `score_history` | Score per memory condition. |
| `file_gb`, `bench_prefill_tps`, `bench_decode_tps` | Weight file size; phone `llama-bench` prefill/decode speed (blank on the PC). |
| `note` | Caveats for the model. |
