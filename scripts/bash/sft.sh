#!/usr/bin/env bash
# Chat model (SFT from the base model) in one go: download → process → train → evaluate.
#
#   bash scripts/bash/sft.sh
#   BASE_MODEL=/path/to/mozaik-150m-base.pt bash scripts/bash/sft.sh
#
# BASE_MODEL defaults to $ROOT/checkpoints/base/mozaik-150m-base.pt (written by base.sh).
# Every step resumes where it stopped; press q during training to save a checkpoint and exit.
# Environment variables: see common.sh.

# shellcheck source=common.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

DATA="$ROOT/data/sft"
CKPT="$ROOT/checkpoints/sft"
BASE_MODEL="${BASE_MODEL:-$ROOT/checkpoints/base/mozaik-150m-base.pt}"

if [[ ! -f "$BASE_MODEL" && ! -f "$CKPT/last.pt" && ! -f "$CKPT/latest.json" ]]; then
    printf 'Base model bulunamadı: %s\nÖnce: bash scripts/bash/base.sh (ya da BASE_MODEL=... verin)\n' \
        "$BASE_MODEL" >&2
    exit 1
fi

prepare_data sft

step "Eğitim (sohbet modeli, base modelden)"
read -r -a RUN <<< "$(launcher)"
"${RUN[@]}" scripts/sft/train.py ${CONFIG_ARGS[@]+"${CONFIG_ARGS[@]}"} --data-dir "$DATA" --checkpoint-dir "$CKPT" \
    --base "$BASE_MODEL" "$@"
if ! finished "$CKPT" chat; then
    stopped_message "$CKPT"
    exit 0
fi

if [[ "${SKIP_EVAL:-0}" == "1" ]]; then
    skip "Değerlendirme" "SKIP_EVAL=1"
else
    step "Değerlendirme"
    "$PY" scripts/sft/evaluate.py ${CONFIG_ARGS[@]+"${CONFIG_ARGS[@]}"} --checkpoint-dir "$CKPT" --data-dir "$DATA" \
        --report "$ROOT/reports/sft.md" ${EVAL_EXTRA[@]+"${EVAL_EXTRA[@]}"}
fi

printf '\nSohbet modeli tamam. Model: %s · rapor: %s\n' "$CKPT" "$ROOT/reports/sft.md"
printf 'Sohbet etmek için: python scripts/sft/chat.py --checkpoint-dir %s\n' "$CKPT"
