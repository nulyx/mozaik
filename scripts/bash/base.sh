#!/usr/bin/env bash
# Base model (Mozaik-300M) in one go: download → process → train → evaluate.
#
#   bash scripts/bash/base.sh                        # all GPUs of this machine (torchrun)
#   NPROC=4 bash scripts/bash/base.sh
#   TORCHRUN_ARGS="--nnodes=4 --nproc_per_node=4 --rdzv_endpoint=host:29500" SKIP_DATA=1 \
#       bash scripts/bash/base.sh                    # several nodes; data prepared once beforehand
#
# Every step resumes where it stopped; press q during training to save a checkpoint and exit.
# Environment variables: see common.sh.

# shellcheck source=common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

DATA="$ROOT/data/full"
CKPT="$ROOT/checkpoints/base"

prepare_data full

step "Eğitim (Mozaik-300M base)"
read -r -a RUN <<< "$(launcher)"
"${RUN[@]}" scripts/base/train.py ${CONFIG_ARGS[@]+"${CONFIG_ARGS[@]}"} --data-dir "$DATA" --checkpoint-dir "$CKPT" "$@"
if ! finished "$CKPT" base; then
    stopped_message "$CKPT"
    exit 0
fi

if [[ "${SKIP_EVAL:-0}" == "1" ]]; then
    skip "Değerlendirme" "SKIP_EVAL=1"
else
    step "Değerlendirme"
    "$PY" scripts/base/evaluate.py ${CONFIG_ARGS[@]+"${CONFIG_ARGS[@]}"} --checkpoint-dir "$CKPT" --data-dir "$DATA" \
        --report "$ROOT/reports/base.md" ${EVAL_EXTRA[@]+"${EVAL_EXTRA[@]}"}
fi

printf '\nBase model tamam. Model: %s · rapor: %s\n' "$CKPT" "$ROOT/reports/base.md"
printf 'Sıradaki: bash scripts/bash/sft.sh\n'
