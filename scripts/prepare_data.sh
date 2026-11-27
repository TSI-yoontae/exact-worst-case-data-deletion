#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -u data_provider/data_factory.py --dataset_root ./dataset "$@"
