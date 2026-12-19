# Paper experiments

Scripts that produce every number the paper needs, with the fixes a reviewer
would ask for:

- **No test-set leakage.** 10% of the training *tracks* per class are held out
  as validation. Checkpoints, temperatures and gate thresholds are all chosen
  on validation. The test set is only used for the final numbers.
- **3 seeds per model**, reported as mean ± std.
- **Calibration**: ECE / NLL / Brier before and after temperature scaling.
- **Gate check**: how many images the paper's 0.85 / 0.50 gate actually routes,
  and gates tuned on validation to route 1–20%.
- **Baselines for the LLM**: max-probability, entropy, margin, ensemble
  disagreement, mutual information and the offline rule-based reviewer,
  compared on error detection (AUROC, AUPR, AURC, risk at 90/95/99% coverage).
- **Corrupted test set**: 11 corruptions × 5 severities (noise, blur, motion
  blur, darkness, overexposure, low contrast, fog, JPEG, pixelation, occlusion,
  rotation), which gives enough CNN mistakes to evaluate the verifier.
- **LLM study**: the exact prompt from `TotalDataSetLLm/llm_reviewer.py`, run
  on routed images, scored on whether DISAGREE lands on real mistakes.
- **Ablation**: plain cross-entropy without mixup (tag `ce`), to show how much
  label smoothing lowers confidence.

## On the server

```bash
# 1. Get the code (skip the 1.2 GB of old .pth files in Git LFS)
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/Bhargav-252006/Bridging-Vision-and-Language-A-Hybrid-CNN-LLM-Framework-for-Robust-Traffic-Sign-Recognition.git llm
cd llm/paper_experiments

# 2. Environment (install the torch build that matches the server's CUDA first,
#    see https://pytorch.org/get-started/locally/)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. Data: downloads the official GTSRB archives (~365 MB, no login needed).
#    Alternatives: --kaggle (needs a Kaggle key) or --source /path/with/Train.csv
python prepare_data.py

# 4. Quick check that everything runs (2 epochs on a small subset, ~2 min)
python train.py --model resnet18 --seed 0 --epochs 2 --limit 2000 --tag smoke
python predict.py --tag smoke --limit 500 --no-corruptions
python evaluate.py --tag smoke --no-rules
rm -rf checkpoints/smoke outputs/logits/smoke outputs/results/smoke outputs/figures/smoke

# 5. Full run inside tmux so it survives disconnects
tmux new -s paper
export OPENROUTER_API_KEY=...     # optional; without it the LLM step is skipped
GPUS="0" bash run_all.sh          # e.g. GPUS="0 1" to train on two GPUs at once
# detach: Ctrl-b d    reattach: tmux attach -t paper
```

Progress is in `logs/`, e.g. `tail -f logs/train_main_convnext_tiny_s0.log`.

**Time.** 9 main + 3 ablation training runs of 30 epochs each. On an RTX
3090 Ti this is about 1.5 hours (ConvNeXt ~9 min per run, the others ~4–5 min). `predict.py`
runs 59 test sets through 12 checkpoints, about 1–2 hours.

**Rerunning.** Trained checkpoints and saved logits are skipped. After adding
seeds, rerun `python predict.py --overwrite`. Run `evaluate.py` and
`llm_eval.py` as often as you like; they only read saved files.

## Steps one by one

| Step | Command | Output |
|---|---|---|
| Data + split | `python prepare_data.py` | `data/raw/` (archives), `data/gtsrb/`, `data/split.json` |
| Train | `python train.py --model convnext_tiny --seed 0` | `checkpoints/main/*.pt`, `*.json` (history, best epoch, time) |
| Logits | `python predict.py` | `outputs/logits/main/*.npz` |
| Analysis | `python evaluate.py` | `outputs/results/main/*.csv`, `outputs/figures/main/*.png` |
| LLM study | `python llm_eval.py --n 400` | `llm_summary.csv`, `llm_per_image.csv` |
| Vision-model study (free, local GPU) | `python vlm_eval.py` | `vlm_summary_<model>.csv`, `vlm_per_image_<model>.csv` |
| Preview | `python corruptions.py` | `outputs/figures/corruption_preview.png` |

`python llm_eval.py --dry-run` prints one prompt without calling the API.

`vlm_eval.py` runs Qwen2.5-VL-7B locally (about 16 GB of GPU memory, downloaded once into the Hugging Face cache) in three settings on the routed images: `text` (top-3 only, no image), `verify` (image + top-3) and `blind` (image only, pick from 43 classes). Same model and prompt for `text` and `verify`, so their difference is what seeing the image adds. `--dry-run` prints the prompts and saves the example input image. Use `--model Qwen/Qwen2.5-VL-3B-Instruct` on a smaller GPU. Two more settings, `verify_hires` and `blind_hires`, show the VLM the original camera crop instead of the 32x32 input (clean images only), to test whether it fails just because the input is tiny. All clean routed images are always in the study set, so the two resolutions are compared on the same images.

### Second dataset (BelgiumTSC)

```bash
bash run_btsc.sh        # downloads BelgiumTSC (~250 MB), trains 3 models x 3 seeds, analysis + tables
```

Everything goes to `runs/btsc/`, so GTSRB results are untouched. Any script runs on BelgiumTSC with `DATASET=btsc` in front of it. The rule-based reviewer and the VLM study are GTSRB-only, because class names and sign families are defined only for GTSRB. `make_tables.py` writes `btsc_*.tex` for the paper.
To compare LLMs: `python llm_eval.py --models meta-llama/llama-3.1-8b-instruct meta-llama/llama-3.3-70b-instruct`
(check the model IDs on openrouter.ai first). Responses are cached in `outputs/llm/`.

## What goes in the paper

| Paper section | File |
|---|---|
| Model / ensemble / TTA results (mean ± std) | `classification.csv` |
| Calibration + reliability diagram | `classification.csv` (`temp_scaled` rows), `reliability_ensemble.png` |
| Why the 0.85 / 0.50 gate routes almost everything | `gate.csv`, `probs=raw` rows |
| Gate after calibration, routing rate vs errors caught | `gate.csv`, `val-tuned` rows |
| Uncertainty baselines vs rule-based reviewer | `error_detection.csv`, `risk_coverage_*.png` |
| Robustness | `corruption_accuracy.csv`, `corruption_accuracy.png` |
| LLM vs rules on routed images | `llm_summary.csv` (+ read the reasons in `llm_per_image.csv`) |
| Does seeing the image help? (text vs verify vs blind, clean vs corrupted) | `vlm_summary_<model>.csv` |
| Label-smoothing ablation | `outputs/results/ce/classification.csv` vs `main` |

Describe the training recipe as the code runs it: AdamW (weight decay 1e-4),
cosine warm restarts (T0 = 10, T_mult = 2), label smoothing 0.1 + focal loss
(γ = 1), mixup (p = 0.3, α = 0.4), batch 128, AMP, gradient clipping 1.0,
30 epochs (two full cosine cycles, ending at the learning-rate minimum), no
early stopping, checkpoint with the best validation accuracy kept,
learning rates 4e-4 / 8e-4 / 6e-4 (ConvNeXt / ResNet / EfficientNet),
ImageNet-pretrained backbones, class-balanced sampling. Entropy is in nats.

The "rule-based reviewer" is `llm_reviewer_mock` in
`TotalDataSetLLm/llm_reviewer.py`. Its rules differ from the six rules in the
current paper draft; either update the paper to match it or change the code
before running.

Copy back `outputs/results/`, `outputs/figures/` and `logs/` (small). The
checkpoints and logits stay on the server; `.gitignore` already excludes
`checkpoints/`, `data/` and `*.pt`.
