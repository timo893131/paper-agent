#!/usr/bin/env bash
# The two kgrun stages of the embedding fine-tuning (see kgrun.toml).
#   data:  passages, synthetic queries and hard negatives -> $KGRUN_STATE/finetune
#   train: training, base vs fine-tuned retrieval evaluation, results zip
set -euo pipefail
# FT_* variables only shrink the run for a local smoke test; Kaggle leaves them empty.
P=${PAPERRAG:-/tmp/ftenv/bin/paperrag}
DATA="$KGRUN_STATE/finetune"
RUN="$KGRUN_STATE/run"

case "${1:?usage: kaggle_finetune.sh data|train}" in
  data)
    "$P" ft split
    "$P" ft data --generator local --out "$DATA" --pdf-dir /tmp/pdfs ${FT_DATA_ARGS:-}
    ;;
  train)
    "$P" ft split
    "$P" ft train --data "$DATA" --out "$RUN" ${FT_TRAIN_ARGS:-}
    rm -rf "$RUN/checkpoints"  # the best epoch is already saved in $RUN/model
    "$P" ft evaluate --model base --label base --memory ${FT_EVAL_ARGS:-}
    "$P" ft evaluate --model "$RUN/model" --label finetuned --memory ${FT_EVAL_ARGS:-}
    mkdir -p "$KGRUN_STATE/results"
    cp -r results/finetune "$KGRUN_STATE/results/"
    "$P" ft bundle --data "$DATA" --run "$RUN" --out "$KGRUN_WORKING/finetune_results.zip"
    ;;
  *) echo "unknown step: $1" >&2; exit 2 ;;
esac
