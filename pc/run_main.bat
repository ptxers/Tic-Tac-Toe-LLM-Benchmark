@echo off
REM The main PC run: every non-optional model in desktop_models.json, all phases. Resumable: run it again after an interruption.
REM Pin a card with --gpu (index or name fragment from nvidia-smi), e.g.:  run_main.bat --gpu "1080 Ti"
cd /d "%~dp0"
python desktop_bench.py %*
pause
