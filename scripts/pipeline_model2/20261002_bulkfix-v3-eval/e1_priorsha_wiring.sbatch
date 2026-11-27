#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=v3ev-priorsha
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=50000M
#SBATCH --output=${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/logs/e1_priorsha_wiring_%j.out
#SBATCH --error=${PROJECT_ROOT}/fcc-surface/runs/20261002_bulkfix-v3-eval/logs/e1_priorsha_wiring_%j.err
# Implementation check of the n-seq output and the prior-sha logging (a short GPU job; an extra wiring check by the implementer, not production generation).
#  (1) gen_v3.py --dry-run --n-seq-out: the N sequence of seed 42, 128 values -> EV/results/n_seq.csv, 64 values -> EV/tmp/n_seq_64.csv (whether the 64 of U equal the first 64 of L).
#      On CPU nodes, torch_scatter of mattergen needs GLIBC_2.32 and cannot be imported (measured 2026-10-02), so run on a GPU node.
#  (2) Second stage: run --wiring-test-only 3 times, not with the CK being trained but with the existing ckpt OLDCKPT (Pt_110_gamma_cell24_bulkfix_fullft_seed42), same seed, same arguments, same job (same node):
#        plain1 (without --log-prior-sha), sha1 (with), plain2 (without), sha2 (with). 8 samples each.
#      Check whether the CIFs of sha1/sha2 and plain1/plain2 agree. Because of GPU non-determinism plain1 and plain2 may already differ, so plain1 vs plain2 is also compared as a baseline.
#      Also check the row count and duplicates of prior_sha.csv, and whether prior_sha is the same for sha1 and sha2 (= whether the random sequence of the prior is reproduced; a prerequisite for the prior-sha match).
# The output goes to EV/tmp/wiring_test/ (not a deliverable). The environment is the same as V3/scripts/gen_v3_run.sbatch and wiring_test_gen.sbatch.
# **partition, gres and time are not written in #SBATCH** (given on the submitting CLI. gpuix: --gres=shard:30 and --time=00:40:00 (measured 4:12 for 6 samples of wiring_test_gen x 3 runs + margin) /
#  gpuxx2: --gres=gpu:1, no --time. Never submit to tokyo or gpuyx).
set -uo pipefail
NFS=${PROJECT_ROOT}
WT=$NFS/${MATTERGEN_MODEL2}
VENV=$NFS/mattergen/.venv
V3=$NFS/fcc-surface/runs/20261001_bulkfix-v3-reflect
SRC=$NFS/fcc-surface/runs/20260929_bulkfix-p2-cell24
EV=$NFS/fcc-surface/runs/20261002_bulkfix-v3-eval
OLDCKPT=$WT/outputs/Pt_110_gamma_cell24_bulkfix_fullft_seed42
echo "started $(date) node=$(hostname) job=${SLURM_JOB_ID-none}"
cd "$WT" || exit 3
source "$VENV/bin/activate"
export PYTHONPATH="$WT" PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=offline
export REQUESTS_CA_BUNDLE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem" SSL_CERT_FILE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem"
MG_FILE=$("$VENV/bin/python" -c "import mattergen; print(mattergen.__file__)")
case "$(readlink -f "$MG_FILE")" in "$(readlink -f "$WT")"/*) : ;; *) echo "FATAL: mattergen.__file__ is not under WT: $MG_FILE" >&2; exit 3 ;; esac
mkdir -p "$EV/results" "$EV/tmp/wiring_test" "$EV/logs"
rc_all=0

echo "=== (1) dry-run of --n-seq-out"
for spec in "128 $EV/results/n_seq.csv" "64 $EV/tmp/n_seq_64.csv"; do
  set -- $spec
  "$VENV/bin/python" "$V3/scripts/gen_v3.py" --ckpt "$OLDCKPT" --target-gamma-abs 2.0 --n-samples "$1" --seed 42 --gs 2.0 --batch-size 64 \
    --out "$EV/tmp/nseq_dryrun_out_$1" --expect-step 11250 --run "$V3" --src "$SRC" --wt "$WT" --dry-run --n-seq-out "$2" 2>&1 | grep -v "Warning\|warn\|import torch_geometric"
  r=${PIPESTATUS[0]}; echo "rc=$r (n=$1 -> $2)"; [ "$r" -eq 0 ] || rc_all=1
done
if [ -s "$EV/results/n_seq.csv" ] && [ -s "$EV/tmp/n_seq_64.csv" ]; then
  echo "n_seq.csv rows (excluding header)=$(($(grep -c . "$EV/results/n_seq.csv") - 1))  n_seq_64.csv rows=$(($(grep -c . "$EV/tmp/n_seq_64.csv") - 1))"
  if head -n 65 "$EV/results/n_seq.csv" | cmp -s - "$EV/tmp/n_seq_64.csv"; then echo "U64==first 64 of L: MATCH"; else echo "U64==first 64 of L: MISMATCH"; rc_all=1; fi
else
  echo "FATAL: n_seq.csv was not produced"; rc_all=1
fi

echo "=== (2) second stage: 4 wiring-test runs (plain1 / sha1 / plain2 / sha2), 8 samples each"
run_gen() {  # $1=label $2...=extra arguments
  local label="$1"; shift
  "$VENV/bin/python" "$V3/scripts/gen_v3.py" --ckpt "$OLDCKPT" --target-gamma-abs 2.08 --n-samples 8 --seed 42 --gs 2.0 --batch-size 8 \
    --out "$EV/tmp/wiring_test/$label" --expect-step 11250 --run "$V3" --src "$SRC" --wt "$WT" --vram-min-gib 10 --wiring-test-only "$@" 2>&1 \
    | grep -v "Warning\|warn\|import torch_geometric"
  local r=${PIPESTATUS[0]}; echo "gen $label rc=$r"; return $r
}
run_gen plain1 || rc_all=1
run_gen sha1 --log-prior-sha || rc_all=1
run_gen plain2 || rc_all=1
run_gen sha2 --log-prior-sha || rc_all=1
for p in plain1 sha1 plain2 sha2; do echo "n_cif($p)=$(ls "$EV/tmp/wiring_test/$p"/gen_*.cif 2>/dev/null | wc -l)"; done
echo "--- cmp: 8 CIFs each (count sha256 matches)"
for pair in "plain1 sha1" "plain1 sha2" "plain2 sha1" "plain2 sha2" "plain1 plain2" "sha1 sha2"; do
  set -- $pair
  n_same=0
  for i in 0 1 2 3 4 5 6 7; do
    a=$(sha256sum "$EV/tmp/wiring_test/$1/gen_$i.cif" 2>/dev/null | cut -d' ' -f1); b=$(sha256sum "$EV/tmp/wiring_test/$2/gen_$i.cif" 2>/dev/null | cut -d' ' -f1)
    [ -n "$a" ] && [ "$a" = "$b" ] && n_same=$((n_same + 1))
  done
  echo "CIF match $1 vs $2: $n_same/8"
done
echo "--- prior_sha.csv (only for --log-prior-sha runs; plain runs do not write it)"
ls "$EV/tmp/wiring_test/sha1/prior_sha.csv" "$EV/tmp/wiring_test/sha2/prior_sha.csv" "$EV/tmp/wiring_test/plain1/prior_sha.csv" 2>&1 | head -3
if [ -s "$EV/tmp/wiring_test/sha1/prior_sha.csv" ]; then
  cut -c1-90 "$EV/tmp/wiring_test/sha1/prior_sha.csv"
  echo "distinct sha(sha1)=$(tail -n +2 "$EV/tmp/wiring_test/sha1/prior_sha.csv" | cut -d, -f3 | sort -u | wc -l)/8"
  if cmp -s "$EV/tmp/wiring_test/sha1/prior_sha.csv" "$EV/tmp/wiring_test/sha2/prior_sha.csv"; then echo "prior_sha.csv sha1 vs sha2: MATCH (the prior is reproduced)"; else echo "prior_sha.csv sha1 vs sha2: DIFFER"; fi
fi
echo "E1_PRIORSHA_WIRING_DONE rc=$rc_all $(date)"
exit $rc_all
