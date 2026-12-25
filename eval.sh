#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# Example: MODEL=llama3 CHECKPOINT=path/to/checkpoint bash eval.sh
# Use the same MODEL for training and evaluation. Full Hub IDs and local paths also work.
case "${MODEL:-qwen}" in
    qwen)   MODEL=Qwen/Qwen2.5-7B-Instruct ;;
    llama2) MODEL=meta-llama/Llama-2-7b-chat-hf ;;
    llama3) MODEL=meta-llama/Llama-3.1-8B-Instruct ;;
esac

DATASET=${DATASET:-stratgeqa_agent}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
: "${CHECKPOINT:?Set CHECKPOINT to the training output directory or a checkpoint-N directory}"

python eval.py \
    --base_model_name_or_path "$MODEL" \
    --model_name_or_path "$CHECKPOINT" \
    --output_dir "$CHECKPOINT/eval" \
    --add_soft_prompts True \
    --parameter_efficient_mode lora+prompt-tuning \
    --dataset "$DATASET" \
    --batch_size 1 \
    --max_length 850 \
    --extract_step_type_tokens memory \
    --num_test 1200 "$@"
