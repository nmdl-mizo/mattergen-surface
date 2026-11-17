#!/bin/bash
# 統括機から run_cpu.sbatch を --wait 付きで投入するヘルパ（開発用）。使い方: sbc.sh <ログ名> <script.py> [args...]
EV=${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval
name="$1"; shift
ssh nfsxx-in "sbatch --wait --output=$EV/logs/${name}_%j.out --error=$EV/logs/${name}_%j.err $EV/scripts/run_cpu.sbatch $EV/scripts/$*"
