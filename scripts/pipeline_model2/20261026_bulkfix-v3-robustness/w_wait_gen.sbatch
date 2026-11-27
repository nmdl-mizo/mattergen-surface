#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=w-wait-gen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1000M
#SBATCH --output=${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness/logs/w_wait_gen_%j.out
#SBATCH --error=${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness/logs/w_wait_gen_%j.err
# Wait-for job that waits, by marker files on NFS, for the completion of g_gen.sbatch of each arm, which runs on a different cluster (the gpuxx partition of the CPU cluster).
# The afterok of the downstream stages (relax, sp) on the gpuix side is attached to this job (afterok cannot be set across clusters). The downstream stages proceed only on success (exit 0).
# Submission: to a CPU partition of the gpuix cluster (-p ix14-23), without --time. The environment variables W_* are passed by the submitting side (--export=ALL).
# Environment variables (W_TAG and W_ARM are required; exit 2 if missing):
#   W_TAG      G_TAG of g_gen.sbatch (e.g. m44)
#   W_ARM      L1 | L2 | L3 | L4 | U (anything else gives exit 2)
#   W_MAX_SEC  upper limit of the wait in seconds (default 36000; W_WAIT_TIMEOUT and exit 1 if exceeded)
#   W_POLL     polling interval in seconds (default 300)
#   W_RUN      location of RUN (default is the real RUN; overridden for witnesses)
# Decision: when $W_RUN/logs/gen_<TAG>_<ARM>_DONE (g_gen.sbatch writes rc on one line) appears,
#   if its content is 0 and $W_RUN/gen_<TAG>/gen/<ARM>/ALL_DONE exists and there is at least one gen_*.cif -> W_WAIT_OK (exit 0). Otherwise -> W_WAIT_FAIL (exit 1).
# exit: 0=W_WAIT_OK / 1=W_WAIT_FAIL or W_WAIT_TIMEOUT / 2=bad input
set -uo pipefail
RUN="${W_RUN:-${PROJECT_ROOT}/fcc-surface/runs/20261026_bulkfix-v3-robustness}"
for v in W_TAG W_ARM; do [ -n "${!v-}" ] || { echo "FATAL: $v is missing (required. exit 2)" >&2; exit 2; }; done
W_MAX_SEC="${W_MAX_SEC:-36000}"; W_POLL="${W_POLL:-300}"
case "$W_ARM" in L1|L2|L3|L4|U) : ;; *) echo "FATAL: W_ARM='$W_ARM' must be one of L1|L2|L3|L4|U" >&2; exit 2 ;; esac
for v in W_MAX_SEC W_POLL; do
  case "${!v}" in ''|*[!0-9]*) echo "FATAL: $v='${!v}' is not a non-negative integer" >&2; exit 2 ;; esac
done
[ "$W_POLL" -ge 1 ] || { echo "FATAL: W_POLL>=1" >&2; exit 2; }
D="$RUN/logs/gen_${W_TAG}_${W_ARM}_DONE"; G="$RUN/gen_${W_TAG}/gen/${W_ARM}"; AD="$G/ALL_DONE"
echo "w_wait_gen started $(date) job=${SLURM_JOB_ID-none} node=$(hostname) tag=$W_TAG arm=$W_ARM max=$W_MAX_SEC poll=$W_POLL RUN=$RUN D=$D G=$G"
t0=$(date +%s)
while :; do
  if [ -e "$D" ]; then
    rc=$(head -1 "$D" 2>/dev/null | tr -d '[:space:]' || true)
    if [ -z "$rc" ]; then
      echo "DONE exists but its content is empty (it may still be being written). Reading it again at the next poll"
    else
      ALL=0; [ -e "$AD" ] && ALL=1
      n=$(find "$G" -maxdepth 1 -name 'gen_*.cif' 2>/dev/null | grep -c . || true)   # returns n=0 even for 0 files (grep -c returns rc=1 for 0 matches)
      if [ "$rc" = "0" ] && [ "$ALL" = 1 ] && [ "$n" -gt 0 ]; then
        echo "W_WAIT_OK tag=$W_TAG arm=$W_ARM rc=$rc all_done=$ALL n_cif=$n"; exit 0
      fi
      echo "W_WAIT_FAIL tag=$W_TAG arm=$W_ARM rc=$rc all_done=$ALL n_cif=$n"; exit 1
    fi
  fi
  if [ $(( $(date +%s) - t0 )) -gt "$W_MAX_SEC" ]; then
    echo "W_WAIT_TIMEOUT tag=$W_TAG arm=$W_ARM (DONE did not appear after waiting ${W_MAX_SEC}s)"; exit 1
  fi
  sleep "$W_POLL"
done
