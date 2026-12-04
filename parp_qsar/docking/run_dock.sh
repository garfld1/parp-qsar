#!/usr/bin/env bash
#
# Prepare the PARP1 chain-A receptor, then dock the COCONUT shortlist and the
# known PARP inhibitors with Vina and rDock and rescore with MM/GBSA.
#
#   parp_qsar/docking/run_dock.sh              full run
#   parp_qsar/docking/run_dock.sh --limit 2    smoke test, separate outdir
#   parp_qsar/docking/run_dock.sh --resume     continue an interrupted run
#
# Extra arguments are forwarded to `python -m parp_qsar dock`, including
# --skip-mmgbsa. Set FORCE_PREP=1 to rebuild an existing receptor directory.
#
# Environment overrides:
#   PY CONDA_ENV INPUT OUTDIR RECEPTOR_DIR WORKERS CPU_PER_JOB
#   EXHAUSTIVENESS RDOCK_ROOT VINA FORCE_PREP

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PY="${PY:-$HOME/miniforge3/envs/${CONDA_ENV:-jak_docking}/bin/python}"
RDOCK_ROOT="${RDOCK_ROOT:-$HOME/JAK SCREENING BACKUP FILES/ensemble_pipeline_new/tools/src/rDock}"
VINA="${VINA:-$HOME/bin/vina}"
RECEPTOR_DIR="${RECEPTOR_DIR:-docking/receptors/parp1}"
RECEPTORS="$RECEPTOR_DIR/receptors.json"
WORKERS="${WORKERS:-1}"
CPU_PER_JOB="${CPU_PER_JOB:-1}"
EXHAUSTIVENESS="${EXHAUSTIVENESS:-16}"

OUTDIR_WAS_SET="${OUTDIR:+1}"
OUTDIR="${OUTDIR:-outputs/docking/parp1}"

for arg in "$@"; do
    if [[ "$arg" == "--limit" && -z "$OUTDIR_WAS_SET" ]]; then
        OUTDIR="${OUTDIR}_smoke"
        break
    fi
done

if [[ ! -x "$PY" ]]; then
    echo "Python not found: $PY" >&2
    exit 1
fi

if [[ -f "$RECEPTORS" && "${FORCE_PREP:-0}" != "1" ]]; then
    echo "==> Using existing receptors: $RECEPTORS"
else
    echo "==> Preparing PARP1 chain A for Vina and rDock"
    "$PY" -m parp_qsar prepare-receptor \
        --outdir "$RECEPTOR_DIR" \
        --rdock-root "$RDOCK_ROOT"
fi

echo "==> Docking into $OUTDIR"
dock_args=(
    --receptors "$RECEPTORS"
    --outdir "$OUTDIR"
    --rdock-root "$RDOCK_ROOT"
    --vina "$VINA"
    --workers "$WORKERS"
    --cpu-per-job "$CPU_PER_JOB"
    --exhaustiveness "$EXHAUSTIVENESS"
)
if [[ -n "${INPUT:-}" ]]; then
    dock_args+=(--input "$INPUT")
fi
set -x
"$PY" -m parp_qsar dock "${dock_args[@]}" "$@"
set +x
