#!/usr/bin/env bash
set -euo pipefail

mkdir -p logs
nohup env PYTHONPATH=src .venv/bin/python -m nailbite.main --config config/default.json > logs/run.log 2>&1 &
echo $!
