@echo off
REM The 4096-token no-forfeit stage for the models whose main runs were done on the phone. On the phone that stage takes
REM hours per move, so it was run on a GPU instead (same GGUF files and quants as the phone catalog in ..\phone\models.json).
cd /d "%~dp0"
python desktop_bench.py --models lfm25-2.6b qwen35-2b r1-distill-1.5b qwen3-4b-2507 phi4-mini qwen35-4b dr-tulu2-4b dsv4pro-heretic-4b ah-mechanic-4b spark-x26-4b spark-x26-4b-unc lumi-4b nemotron35-bolt-e4b %*
pause
