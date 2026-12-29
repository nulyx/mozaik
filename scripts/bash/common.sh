#!/usr/bin/env bash
# shellcheck disable=SC2034  # variables here are used by the scripts that source this file
# Shared helpers for pilot.sh, base.sh and sft.sh (sourced, not run directly).
#
# Environment variables (all optional):
#   ROOT        where data/, checkpoints/ and reports/ go (default: repository root),
#               e.g. ROOT=/content/drive/MyDrive/mozaik
#   PYTHON      Python interpreter (default: python)
#   CONFIG      run config instead of the stage's default (passed to train and evaluate)
#   SKIP_DATA=1 skip download and processing (data already prepared)
#   SKIP_EVAL=1 skip evaluation after training
#   EVAL_ARGS   extra options for the evaluation script, e.g. "--limit 500" or "--tasks="
#   NPROC       GPUs per node for torchrun (base, sft; default: all visible GPUs)
#   TORCHRUN_ARGS  full torchrun options for several nodes, e.g.
#               "--nnodes=4 --nproc_per_node=4 --rdzv_endpoint=host:29500"

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ROOT="${ROOT:-$REPO}"
PY="${PYTHON:-python}"
CONFIG_ARGS=()
if [[ -n "${CONFIG:-}" ]]; then
    CONFIG_ARGS=(--config "$CONFIG")
fi
read -r -a EVAL_EXTRA <<< "${EVAL_ARGS:-}"
cd "$REPO"

TOTAL_STEPS=4
CURRENT_STEP=0

step() {
    CURRENT_STEP=$((CURRENT_STEP + 1))
    printf '\n\033[1m==== [%d/%d] %s ====\033[0m\n' "$CURRENT_STEP" "$TOTAL_STEPS" "$1"
}

skip() {
    CURRENT_STEP=$((CURRENT_STEP + 1))
    printf '\n==== [%d/%d] %s: atlandı (%s) ====\n' "$CURRENT_STEP" "$TOTAL_STEPS" "$1" "$2"
}

# prepare_data <target>: 1. download, 2. process (both resume where they stopped)
prepare_data() {
    local target="$1"
    local raw="$ROOT/data/raw/$target" data="$ROOT/data/$target"
    if [[ "${SKIP_DATA:-0}" == "1" ]]; then
        skip "Veri indirme" "SKIP_DATA=1"
        skip "Veri işleme" "SKIP_DATA=1"
        return
    fi
    step "Veri indirme ($target)"
    "$PY" scripts/data/download.py --target "$target" --raw-dir "$raw"
    step "Veri işleme ($target)"
    "$PY" scripts/data/process.py --target "$target" --raw-dir "$raw" --data-dir "$data"
}

# launcher: python for one GPU, torchrun for several GPUs or nodes
launcher() {
    if [[ -n "${TORCHRUN_ARGS:-}" ]]; then
        # shellcheck disable=SC2086  # TORCHRUN_ARGS holds several options
        echo torchrun $TORCHRUN_ARGS
        return
    fi
    local n="${NPROC:-}"
    if [[ -z "$n" ]]; then
        if [[ "${CUDA_VISIBLE_DEVICES+x}" == "x" ]]; then
            if [[ -z "$CUDA_VISIBLE_DEVICES" || "$CUDA_VISIBLE_DEVICES" == "NoDevFiles" ]]; then
                n=0
            else
                local IFS=,
                local -a devs=()
                read -r -a devs <<< "$CUDA_VISIBLE_DEVICES"
                n=0
                local d
                for d in "${devs[@]}"; do
                    [[ -n "$d" ]] && n=$((n + 1))
                done
            fi
        else
            n="$(nvidia-smi -L 2>/dev/null | grep -c GPU || true)"
        fi
    fi
    if [[ "${n:-0}" -gt 1 ]]; then
        echo torchrun --standalone --nproc_per_node="$n"
    else
        echo "$PY"
    fi
}

# finished <checkpoint dir> <suffix>: true when training exported its final model
finished() {
    compgen -G "$1/*-$2.pt" > /dev/null
}

stopped_message() {
    printf '\nEğitim bitmeden durdu. Checkpoint: %s/last.pt\n' "$1"
    printf 'Kaldığı yerden devam etmek için aynı komutu yeniden çalıştırın.\n'
}
