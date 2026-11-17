#!/bin/bash
#SBATCH --get-user-env
#SBATCH --partition=gpuix
#SBATCH --gres=shard:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2000M
# 設計図101 AC-1 の VRAM witness（5 分以内の短いジョブ。投入側 CLI: --time=00:05:00 --job-name=d101-vram-wit）。
# runner_guards.py vram-precheck を --min-free-gib 999（必ず足りない → rc≠0）と 0（必ず足りる → rc=0）で呼ぶだけ。b_ft_v3_gpuix.sbatch と同じ python・同じ呼び方。
set -uo pipefail
NFS=${PROJECT_ROOT}
VENV=$NFS/mattergen/.venv
echo "node=$(hostname) job=${SLURM_JOB_ID-none} date=$(date -Iseconds) CUDA_VISIBLE_DEVICES=$(printenv CUDA_VISIBLE_DEVICES || echo '<unset>')"
echo "nvidia-smi: $(nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free --format=csv,noheader | paste -sd';' -)"
echo "## (1) --min-free-gib 999 （期待: rc≠0）"
"$VENV/bin/python" "$NFS/bin/runner_guards.py" vram-precheck --min-free-gib 999
rc999=$?
echo "rc999=$rc999"
echo "## (2) --min-free-gib 0 （期待: rc=0）"
"$VENV/bin/python" "$NFS/bin/runner_guards.py" vram-precheck --min-free-gib 0
rc0=$?
echo "rc0=$rc0"
echo "## (3) --min-free-gib 61.02 （b_ft_v3_gpuix.sbatch の既定の閾値。この時点の実測。結果はどちらでもよい）"
"$VENV/bin/python" "$NFS/bin/runner_guards.py" vram-precheck --min-free-gib 61.02
rc6102=$?
echo "rc6102=$rc6102"
if [ "$rc999" -ne 0 ] && [ "$rc0" -eq 0 ]; then echo "D101_VRAM_WITNESS PASS (999→rc=$rc999≠0, 0→rc=$rc0)"; exit 0; else echo "D101_VRAM_WITNESS FAIL (999→rc=$rc999, 0→rc=$rc0)"; exit 1; fi
