#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# Example: MODEL=llama3 bash train.sh
# Use the same MODEL for training and evaluation. Full Hub IDs and local paths also work.
case "${MODEL:-qwen}" in
    qwen)   MODEL=Qwen/Qwen2.5-7B-Instruct ;;
    llama2) MODEL=meta-llama/Llama-2-7b-chat-hf ;;
    llama3) MODEL=meta-llama/Llama-3.1-8B-Instruct ;;
esac

DATASET=${DATASET:-stratgeqa_agent}
OUTPUT_DIR=${OUTPUT_DIR:-checkpoints/$MODEL/$DATASET/$(date +%Y%m%d-%H%M%S)}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

python train.py \
    --model_name_or_path "$MODEL" \
    --add_soft_prompts True \
    --num_general_prefix_tokens 3 \
    --num_special_prefix_tokens 4 \
    --parameter_efficient_mode lora+prompt-tuning \
    --dataset "$DATASET" \
    --bf16 True \
    --output_dir "$OUTPUT_DIR" \
    --model_max_length 850 \
    --num_train_epochs 12 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --evaluation_strategy epoch \
    --save_strategy epoch \
    --save_total_limit 12 \
    --learning_rate 1e-4 \
    --weight_decay 0 \
    --warmup_ratio 0.05 \
    --lr_scheduler_type cosine \
    --logging_steps 1 \
    --optim adamw_torch \
    --gradient_accumulation_steps 16 \
    --extract_step_type_tokens memory \
    --num_test 1200 \
    --lora_module mlp \
    --report_to none "$@"
