#!/usr/bin/env bash
set -euo pipefail

rl="$(cd "$(dirname "$0")" && pwd)"
cd "$rl/../.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
num_epochs=2
step_args=()
usage() {
    echo "Usage: train.sh [--num-epochs N] [--freeze-step-embeddings|--train-step-embeddings] [run-dir]" >&2
    exit 2
}
while (( $# )); do
    case "$1" in
        --num-epochs)
            [[ ${2:-} =~ ^[1-9][0-9]*$ ]] || usage
            num_epochs="$2"
            shift 2 ;;
        --train-step-embeddings|--freeze-step-embeddings)
            (( ${#step_args[@]} == 0 )) || usage
            step_args+=("$1")
            shift ;;
        -*) usage ;;
        *) break ;;
    esac
done
(( $# <= 1 )) || usage
out="${1:-$rl/run-strategyqa}"
mkdir "$out"  # Use a fresh directory to protect existing checkpoints.

# 1. Train SFT for approximately one epoch.
python train.py \
    --model_name_or_path Qwen/Qwen2.5-7B-Instruct \
    --dataset stratgeqa_agent --add_soft_prompts True \
    --parameter_efficient_mode lora+prompt-tuning --extract_step_type_tokens memory \
    --num_general_prefix_tokens 3 --num_special_prefix_tokens 4 --lora_module mlp \
    --model_max_length 850 --per_device_train_batch_size 1 --gradient_accumulation_steps 16 \
    --learning_rate 2e-4 --warmup_steps 1000 --lr_scheduler_type cosine --optim adamw_torch \
    --weight_decay 0 --int8_training True --fp16 True --max_steps 100 --save_strategy steps \
    --save_steps 100 --save_only_model True --evaluation_strategy no --seed 42 \
    --report_to none --output_dir "$out/sft"

# 2. Continue from the saved SFT checkpoint for GRPO.
python "$rl/grpo.py" \
    --sft "$out/sft/checkpoint-100" --output "$out/grpo" \
    --num-epochs "$num_epochs" --int8 --new-tokens 512 --process-weight 0.25 --batch-size 32 "${step_args[@]}"
