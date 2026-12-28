#!/usr/bin/env bash
set -euo pipefail

sft_epochs=1
grpo_epochs=2

rl="$(cd "$(dirname "$0")" && pwd)"
cd "$rl/../.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
step_args=()
case ${1:-} in
    --train-step-embeddings|--freeze-step-embeddings) step_args+=("$1"); shift ;;
esac
if (( $# > 1 )) || [[ ${1:-} == -* ]]; then
    echo "Usage: train.sh [--freeze-step-embeddings|--train-step-embeddings] [run-dir]" >&2
    exit 2
fi
out="${1:-$rl/run-strategyqa}"
mkdir "$out"  # Use a fresh directory to protect existing checkpoints.

# 1. Save a checkpoint after each SFT epoch and the final adapter in sft/.
python train.py \
    --model_name_or_path Qwen/Qwen2.5-7B-Instruct \
    --dataset stratgeqa_agent --add_soft_prompts True \
    --parameter_efficient_mode lora+prompt-tuning --extract_step_type_tokens memory \
    --num_general_prefix_tokens 3 --num_special_prefix_tokens 4 --lora_module mlp \
    --model_max_length 850 --per_device_train_batch_size 1 --gradient_accumulation_steps 16 \
    --learning_rate 2e-4 --warmup_steps 1000 --lr_scheduler_type cosine --optim adamw_torch \
    --weight_decay 0 --int8_training True --fp16 True --num_train_epochs "$sft_epochs" --save_strategy epoch \
    --evaluation_strategy no --seed 42 \
    --report_to none --output_dir "$out/sft"

# 2. Continue from the saved SFT checkpoint for GRPO.
GRPO_EPOCHS="$grpo_epochs" python "$rl/grpo.py" \
    --sft "$out/sft" --output "$out/grpo" \
    --int8 --new-tokens 512 --process-weight 0.25 --batch-size 32 "${step_args[@]}"
