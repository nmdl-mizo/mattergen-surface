#!/bin/bash
# Helper that submits run_cpu.sbatch with --wait from the login host (for development). Usage: sbc.sh <log name> <script.py> [args...]
EV=${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval
name="$1"; shift
ssh nfsxx-in "sbatch --wait --output=$EV/logs/${name}_%j.out --error=$EV/logs/${name}_%j.err $EV/scripts/run_cpu.sbatch $EV/scripts/$*"
