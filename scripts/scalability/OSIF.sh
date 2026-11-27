#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
python -u run.py --task_name scalability "$@"
