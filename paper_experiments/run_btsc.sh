#!/usr/bin/env bash
# Second dataset: BelgiumTSC (62 classes). Same recipe, models and seeds as the
# GTSRB study. Everything goes to runs/btsc/, so the GTSRB results are untouched.
# The rule-based reviewer and the vision-language study need GTSRB class names,
# so they are skipped here.
#
#   bash run_btsc.sh
#   GPUS="0 1" bash run_btsc.sh
set -euo pipefail
cd "$(dirname "$0")"
export DATASET=btsc

GPUS=${GPUS:-0}
SEEDS=${SEEDS:-"0 1 2"}
OUT=runs/btsc
mkdir -p "$OUT/logs"

# ── 0. data ──
if [ ! -f data/split_btsc.json ]; then
  python prepare_data.py 2>&1 | tee "$OUT/logs/prepare_data.log"
fi

# ── 1. training ──
jobs=()
for seed in $SEEDS; do
  for model in convnext_tiny resnet18 efficientnet_b0; do
    jobs+=("$model $seed main")
  done
done
# plain cross-entropy ablation, same seeds
for seed in $SEEDS; do
  for model in convnext_tiny resnet18 efficientnet_b0; do
    jobs+=("$model $seed ce --loss ce --no-mixup")
  done
done

read -ra gpu_list <<< "$GPUS"
n_gpu=${#gpu_list[@]}
for g in "${!gpu_list[@]}"; do
  (
    for i in "${!jobs[@]}"; do
      [ $((i % n_gpu)) -eq "$g" ] || continue
      read -r model seed tag extra <<< "${jobs[$i]}"
      if [ -f "$OUT/checkpoints/$tag/${model}_s${seed}.json" ]; then
        echo "skip $model seed $seed ($tag): already trained"
        continue
      fi
      echo "GPU ${gpu_list[$g]}: training $model seed $seed ($tag, btsc)"
      log="$OUT/logs/train_${model}_s${seed}.log"
      [ "$tag" = "main" ] || log="$OUT/logs/train_${tag}_${model}_s${seed}.log"
      CUDA_VISIBLE_DEVICES=${gpu_list[$g]} python train.py --model "$model" --seed "$seed" --tag "$tag" $extra \
        > "$log" 2>&1
    done
  ) &
done
wait
echo "training finished"

# ── 2. logits, 3. analysis ──
CUDA_VISIBLE_DEVICES=${gpu_list[0]} python predict.py --tag main 2>&1 | tee "$OUT/logs/predict.log"
python evaluate.py --tag main --no-rules 2>&1 | tee "$OUT/logs/evaluate.log"
CUDA_VISIBLE_DEVICES=${gpu_list[0]} python predict.py --tag ce --no-corruptions 2>&1 | tee "$OUT/logs/predict_ce.log"
python evaluate.py --tag ce --no-rules 2>&1 | tee "$OUT/logs/evaluate_ce.log"
python make_tables.py 2>&1 | tee "$OUT/logs/make_tables.log"

echo "btsc done: see $OUT/outputs/"
