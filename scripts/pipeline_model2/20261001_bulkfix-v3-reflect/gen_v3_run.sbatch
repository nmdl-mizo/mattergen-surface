#!/bin/bash
#SBATCH --get-user-env
#SBATCH --job-name=v3-gen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=50000M
#
# 設計図71 §3-5（S5 smoke）・§3-7（S6 補助の腕）: gen_v3.py を1腕ぶん実行する包み。環境の転記元は SRC/scripts/c1_gen.sbatch（WT の venv・PYTHONPATH=WT・
# mattergen.__file__ が WT 配下であることの検査）。**partition・gres・time は #SBATCH に書かない**。投入側が CLI で渡す
#   （gpuix: --gres=shard:30 と --time 必須（D3）／gpuxx2: --gres=gpu:1・--time なし。tokyo・gpuyx には投入しない）。--job-name/--output/--error も投入側。
# 引数: --arm {smoke_t1,smoke_tm,smoke_t3,aux_t1,aux_q01}
#   （r3）目標は label_offset=gamma_top_asym の新定義。constants.json の targets_abs_top／aux_t1_top／aux_q01_top を読む。
#   smoke_*: 目標 = constants.json targets_abs_top の t_1／t_m／t_3（絶対値）、64 件、原子数キー MIYAMOTO_SF_PT110_CELL24_V3
#   aux_t1 : 目標 = aux_t1_top（= t_1 + label_offset）、128 件、キー MIYAMOTO_SF_PT110_CELL24_V3_N52AUX
#   aux_q01: 目標 = aux_q01_top（csv_top の train の 1 パーセンタイル）、128 件、同上
#   共通: seed 42、gs 2.0、batch-size 64、checkpoint WT/outputs/Pt_110_gammatop_cell24_v3reflect_seed42（環境変数 V3_CKPT で差し替え可）、
#   --expect-step は constants.json の expected_global_step。出力 V3/gen/<arm>/。
# 目印（V3/logs/）: gen_<arm>_DONE（中身 rc。既にあれば再投入禁止で停止）。完了マーカ V3/gen/<arm>/ALL_DONE は gen_v3.py が runner_guards で書く（n_cif>0 ガード）。
# 環境変数 GEN_DRYRUN=1: gen_v3.py --dry-run（引数・パス・定数・足場・N の抽選・seed の表示まで。モデルは読まない）。
set -uo pipefail

ARM=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --arm) ARM="${2:?}"; shift 2 ;;
    *) echo "ERROR: 未知の引数 $1" >&2; exit 2 ;;
  esac
done
case "$ARM" in smoke_t1|smoke_tm|smoke_t3|aux_t1|aux_q01) : ;; *) echo "FATAL: --arm は smoke_t1/smoke_tm/smoke_t3/aux_t1/aux_q01: '$ARM'" >&2; exit 2 ;; esac

NFS_ROOT=${PROJECT_ROOT}
WT="$NFS_ROOT/mattergen/.claude/worktrees/bulkfix-cell23"
VENV="$NFS_ROOT/mattergen/.venv"
SRC="$NFS_ROOT/fcc-surface/runs/20260929_bulkfix-p2-cell24"
RUN="$NFS_ROOT/fcc-surface/runs/20261001_bulkfix-v3-reflect"
CKPT="${V3_CKPT:-$WT/outputs/Pt_110_gammatop_cell24_v3reflect_seed42}"   # r3
DONE="$RUN/logs/gen_${ARM}_DONE"
PY="$VENV/bin/python"

read -r TARGET NS KEY EXPECT < <("$PY" - "$RUN/results/constants.json" "$ARM" <<'PYEOF'
import json, sys
c = json.load(open(sys.argv[1])); arm = sys.argv[2]
tg = c["targets_abs_top"]; k = c["num_atoms_keys"]  # r3: label_offset=gamma_top_asym の新定義（キーが無ければ KeyError）
m = {"smoke_t1": (tg["t_1"], 64, k["V3"]), "smoke_tm": (tg["t_m"], 64, k["V3"]), "smoke_t3": (tg["t_3"], 64, k["V3"]),
     "aux_t1": (c["aux_t1_top"], 128, k["V3_N52AUX"]), "aux_q01": (c["aux_q01_top"], 128, k["V3_N52AUX"])}
t, n, key = m[arm]
print(repr(float(t)), n, key, int(c["expected_global_step"]))
PYEOF
)
echo "Job started at: $(date)  JobID: ${SLURM_JOB_ID-none}  Node: ${SLURMD_NODENAME-none}  arm=$ARM target=$TARGET n=$NS key=$KEY expect_step=$EXPECT ckpt=$CKPT"
[ -n "$TARGET" ] && [ -n "$NS" ] && [ -n "$KEY" ] && [ -n "$EXPECT" ] || { echo "FATAL: constants.json から目標・件数が解決できない" >&2; exit 2; }

cd "$WT" || { echo "FATAL: cd WT failed"; exit 3; }
source "$VENV/bin/activate"
export PYTHONPATH="$WT"
export PYTHONDONTWRITEBYTECODE=1
export REQUESTS_CA_BUNDLE="$VENV/lib/python3.10/site-packages/certifi/cacert.pem"
export SSL_CERT_FILE="$REQUESTS_CA_BUNDLE"
export WANDB_MODE=offline

MG_FILE=$("$PY" -c "import mattergen; print(mattergen.__file__)")
echo "mattergen.__file__=$MG_FILE"
case "$(readlink -f "$MG_FILE")" in
  "$(readlink -f "$WT")"/*) : ;;
  *) echo "FATAL: mattergen.__file__ が WT 配下でない: $MG_FILE" >&2; exit 3 ;;
esac

if [ "${GEN_DRYRUN-0}" = "1" ]; then
  "$PY" "$RUN/scripts/gen_v3.py" --ckpt "$CKPT" --target-gamma-abs "$TARGET" --n-samples "$NS" --seed 42 --gs 2.0 --batch-size 64 \
    --out "$RUN/gen/$ARM" --expect-step "$EXPECT" --num-atoms-key "$KEY" --run "$RUN" --src "$SRC" --wt "$WT" --dry-run
  exit $?
fi

mkdir -p "$RUN/logs"
if [ -e "$DONE" ]; then
  echo "FATAL: $DONE が既にある（同じ腕の再投入禁止。既存の DONE を上書きしない）" >&2
  exit 2
fi
"$PY" "$RUN/scripts/gen_v3.py" --ckpt "$CKPT" --target-gamma-abs "$TARGET" --n-samples "$NS" --seed 42 --gs 2.0 --batch-size 64 \
  --out "$RUN/gen/$ARM" --expect-step "$EXPECT" --num-atoms-key "$KEY" --run "$RUN" --src "$SRC" --wt "$WT"
rc=$?
echo "$rc" > "$DONE"
echo "Job ended at: $(date)"
echo "GEN_V3_SBATCH_DONE arm=$ARM rc=$rc"
exit $rc
