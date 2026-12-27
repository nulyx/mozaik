#!/usr/bin/env bash
# Pilot (Mozaik-20M) in one go: download → process → train → evaluate.
#
#   bash scripts/bash/pilot.sh                       # everything under the repository
#   ROOT=/content/drive/MyDrive/mozaik bash scripts/bash/pilot.sh
#   bash scripts/bash/pilot.sh --lr 3e-3             # extra options go to the training script
#
# Every step resumes where it stopped; press q during training to save a checkpoint and exit.
# Environment variables: see common.sh.

# shellcheck source=common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

DATA="$ROOT/data/pilot"
CKPT="$ROOT/checkpoints/pilot"

prepare_data pilot

step "Eğitim (Mozaik-20M)"
"$PY" scripts/pilot/train.py ${CONFIG_ARGS[@]+"${CONFIG_ARGS[@]}"} --data-dir "$DATA" --checkpoint-dir "$CKPT" "$@"
if ! finished "$CKPT" base; then
    stopped_message "$CKPT"
    exit 0
fi

if [[ "${SKIP_EVAL:-0}" == "1" ]]; then
    skip "Değerlendirme" "SKIP_EVAL=1"
else
    step "Değerlendirme"
    "$PY" scripts/pilot/evaluate.py ${CONFIG_ARGS[@]+"${CONFIG_ARGS[@]}"} --checkpoint-dir "$CKPT" --data-dir "$DATA" \
        --report "$ROOT/reports/pilot.md" ${EVAL_EXTRA[@]+"${EVAL_EXTRA[@]}"}
fi

printf '\nPilot tamam. Model: %s · rapor: %s\n' "$CKPT" "$ROOT/reports/pilot.md"
printf 'Denemek için: python scripts/pilot/generate.py --checkpoint-dir %s\n' "$CKPT"
