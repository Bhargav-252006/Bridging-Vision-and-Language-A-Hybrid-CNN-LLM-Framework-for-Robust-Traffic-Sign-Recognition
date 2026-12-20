#!/usr/bin/env bash
# Runs the whole study. Safe to rerun: finished checkpoints and logits are skipped.
#
#   bash run_all.sh                 # one GPU
#   GPUS="0 1 2" bash run_all.sh    # spread training over several GPUs
#   SEEDS="0 1 2 3 4" bash run_all.sh
#   ABLATION=0 bash run_all.sh      # skip the plain cross-entropy ablation (same seeds as SEEDS)
#   VLM=0 bash run_all.sh           # skip the vision-language model study
set -euo pipefail
cd "$(dirname "$0")"

GPUS=${GPUS:-0}
SEEDS=${SEEDS:-"0 1 2"}
ABLATION=${ABLATION:-1}
mkdir -p logs

# ── 0. data ──
if [ ! -f data/split.json ]; then
  python prepare_data.py 2>&1 | tee logs/prepare_data.log
fi

# ── 1. training jobs: "<model> <seed> <tag> <extra args>" ──
jobs=()
for seed in $SEEDS; do
  for model in convnext_tiny resnet18 efficientnet_b0; do
    jobs+=("$model $seed main")
  done
done
if [ "$ABLATION" = "1" ]; then
  for seed in ${ABLATION_SEEDS:-$SEEDS}; do
    for model in convnext_tiny resnet18 efficientnet_b0; do
      jobs+=("$model $seed ce --loss ce --no-mixup")
    done
  done
fi

read -ra gpu_list <<< "$GPUS"
n_gpu=${#gpu_list[@]}
for g in "${!gpu_list[@]}"; do
  (
    for i in "${!jobs[@]}"; do
      [ $((i % n_gpu)) -eq "$g" ] || continue
      read -r model seed tag extra <<< "${jobs[$i]}"
      if [ -f "checkpoints/$tag/${model}_s${seed}.json" ]; then
        echo "skip $model seed $seed ($tag): already trained"
        continue
      fi
      echo "GPU ${gpu_list[$g]}: training $model seed $seed ($tag)"
      CUDA_VISIBLE_DEVICES=${gpu_list[$g]} python train.py --model "$model" --seed "$seed" --tag "$tag" $extra \
        > "logs/train_${tag}_${model}_s${seed}.log" 2>&1
    done
  ) &
done
wait
echo "training finished"

# ── 2. logits ──
CUDA_VISIBLE_DEVICES=${gpu_list[0]} python predict.py --tag main 2>&1 | tee logs/predict_main.log
if [ "$ABLATION" = "1" ]; then
  CUDA_VISIBLE_DEVICES=${gpu_list[0]} python predict.py --tag ce --no-corruptions 2>&1 | tee logs/predict_ce.log
fi

# ── 3. analysis ──
python evaluate.py --tag main 2>&1 | tee logs/evaluate_main.log
if [ "$ABLATION" = "1" ]; then
  python evaluate.py --tag ce 2>&1 | tee logs/evaluate_ce.log
fi
python corruptions.py

# ── 4. LLM study (only if a key is set) ──
if [ -n "${OPENROUTER_API_KEY:-}" ]; then
  python llm_eval.py --tag main 2>&1 | tee logs/llm_eval.log
else
  echo "OPENROUTER_API_KEY not set: skipping llm_eval.py (run it later)"
fi

# ── 5. vision-language model study (free, runs locally on the GPU) ──
if [ "${VLM:-1}" = "1" ]; then
  CUDA_VISIBLE_DEVICES=${gpu_list[0]} python vlm_eval.py --tag main 2>&1 | tee logs/vlm_eval.log
fi

echo "all done: see outputs/results/ and outputs/figures/"
