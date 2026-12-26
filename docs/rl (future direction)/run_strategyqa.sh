#!/usr/bin/env bash
set -euo pipefail
rl="$(cd "$(dirname "$0")" && pwd)"
cd "$rl/../.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
out="$rl/run-strategyqa"
model=Qwen/Qwen2.5-7B-Instruct
ck="$out/sft/checkpoint-100"
common=(--dataset stratgeqa_agent --add_soft_prompts True
        --parameter_efficient_mode lora+prompt-tuning --extract_step_type_tokens memory)

evaluate() {
    python "$rl/paper_sft.py" eval "${common[@]}" --base_model_name_or_path "$model" \
        --model_name_or_path "$1" --output_dir "$2" --batch_size 64 \
        --max_length 850 --num_test 1200 --load_in_8bit True --seed 300
}

# Keep the original warmup schedule and stop at the first epoch boundary.
mkdir "$out"
python "$rl/paper_sft.py" train "${common[@]}" --model_name_or_path "$model" \
    --num_general_prefix_tokens 3 --num_special_prefix_tokens 4 --lora_module mlp \
    --model_max_length 850 --per_device_train_batch_size 1 --gradient_accumulation_steps 16 \
    --learning_rate 2e-4 --warmup_steps 1000 --lr_scheduler_type cosine --optim adamw_torch \
    --weight_decay 0 --int8_training True --fp16 True --max_steps 100 --save_strategy steps \
    --save_steps 100 --save_only_model True --evaluation_strategy no --seed 42 \
    --report_to none --output_dir "$out/sft"
evaluate "$ck" "$out/eval-sft"
python "$rl/grpo.py" --int8 --sft "$ck" --new-tokens 512 --process-weight 0.25 \
    --output "$out/grpo" --batch-size 32
evaluate "$out/grpo" "$out/eval-grpo"
