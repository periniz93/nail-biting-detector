#!/usr/bin/env bash
set -euo pipefail

source .venv/bin/activate
PYTHONPATH=src python -m nailbite.main --config config/default.json --preview
