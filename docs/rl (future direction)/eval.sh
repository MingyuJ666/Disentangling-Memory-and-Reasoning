#!/usr/bin/env bash
set -euo pipefail

rl="$(cd "$(dirname "$0")" && pwd)"
cd "$rl/../.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
if (( $# > 1 )) || [[ ${1:-} == -* ]]; then
    echo "Usage: eval.sh [run-dir]" >&2
    exit 2
fi
out="${1:-$rl/run-strategyqa}"
results="$(mktemp -d "$out/eval-XXXXXX")"
echo "Saving predictions to $results"

# Use identical decoding and scoring settings for both checkpoints.
settings=(
    --base_model_name_or_path Qwen/Qwen2.5-7B-Instruct
    --dataset stratgeqa_agent --add_soft_prompts True
    --parameter_efficient_mode lora+prompt-tuning --extract_step_type_tokens memory
    --load_in_8bit True --decoding_scheme greedy --batch_size 64
    --max_length 850 --num_test 1200 --seed 300
)

echo "Evaluating SFT"
sft="$out/sft"
# Older runs may only have the step-100 checkpoint.
if [[ ! -f "$sft/adapter_config.json" && -d "$sft/checkpoint-100" ]]; then
    sft="$sft/checkpoint-100"
fi
python eval.py "${settings[@]}" \
    --model_name_or_path "$sft" --output_dir "$results/sft"

echo "Evaluating GRPO"
python eval.py "${settings[@]}" \
    --model_name_or_path "$out/grpo" --output_dir "$results/grpo"
