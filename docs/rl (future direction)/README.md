# Future Direction: Reinforcement Learning for Memory and Reasoning

One direction for future work is to use reinforcement learning to teach a model when to recall facts and when to draw inferences. After supervised fine-tuning, we could use Group Relative Policy Optimization (GRPO) to compare multiple responses to the same question. Beyond final answer accuracy, we could reward factual support for memory steps and logical consistency in reasoning steps.

An open question is whether this feedback improves the model’s ability to distinguish recall from reasoning. We could test this by comparing against an answer-only reward and evaluating both step quality and final answer accuracy on held-out questions.

## StrategyQA after one epoch of SFT

We trained Qwen2.5-7B-Instruct with LoRA and soft prompts for approximately one epoch (100 optimizer steps), then continued from that checkpoint for one epoch of GRPO.

| Training | Correct | Accuracy | Change from SFT |
| --- | ---: | ---: | ---: |
| One epoch of SFT | 381/686 | 55.54% | — |
| Same SFT checkpoint + GRPO | 523/686 | 76.24% | +20.70 pp |

GRPO improved final answer accuracy by 142 net correct answers in this run. The SFT checkpoint was still in learning rate warmup. This comparison does not isolate the contribution of the process reward or measure reasoning quality.

### Evaluation protocol

1. **Test set.** Both checkpoints see the same 686 questions in file order. The [cleaned StrategyQA test file](../../load_data/dataset_folder/StrategyQA_test_clean.json) contains 687 entries. The [data loader](../../load_data/preprocess.py) skips zero-based index 49 because it has no reference steps. Index 532 also occurs in training and both models answered it correctly.
2. **Input.** Each prompt contains `Question: `, the question, a newline and the learned prefix tokens. The model generates its own memory steps, reasoning steps and answer. Reference steps and gold answers are withheld from the prompt.
3. **Decoding.** The [repository evaluator](../../eval.py) uses the INT8 backbone and each checkpoint’s LoRA adapter and soft prompts. It generates one greedy completion per question in batches of 64. The 850-token limit includes the left-padded input. The test cap of 1,200 exceeds the dataset size, so all eligible questions are evaluated.
4. **Scoring.** The [answer extractor](../../load_data/preprocess.py) takes the first match for `The answer is: ` followed by a number, `True` or `False`. Matching ignores case, but the extracted string must equal the gold answer exactly. A missing match counts as incorrect. Intermediate steps receive no evaluation score. Accuracy is the number of correct answers divided by 686.

To verify the table from [predictions.csv](predictions.csv), compare each of the `sft` and `grpo` columns with `gold` over all rows, including blanks. Empty cells indicate extraction failures. The reported gain is the difference in accuracy, in percentage points, and includes changes in how often the model produces a parseable answer.

### Training and evaluation

GRPO samples four completions per question with a limit of 512 new tokens. Each completion earns 1 for a correct final answer plus up to 0.25 for matching the reference steps. The [process score](process_reward.py) matches memory and reasoning steps in order using word and bigram overlap within each step type. Only the LoRA weights are updated. The run used 1,603 training questions and 51 updates.

From the repository root, use the [Qwen environment](../qwen/README.md) with bitsandbytes 0.48.2 and a single GPU.

```bash
bash "docs/rl (future direction)/run_strategyqa.sh"
```

The script creates a fresh `run-strategyqa/` directory beside the script and stops if it already exists. It saves the SFT checkpoint at step 100 and runs both evaluations through [the repository evaluator](../../eval.py). To run an answer-only control in a separate directory, set `--process-weight` to 0 and change the output directory in the script.

### Evaluate saved checkpoints without retraining

Run the following in Bash from the repository root using the same environment. Set `out` to the directory containing the saved `sft/checkpoint-100` and `grpo` directories. Keep `sft/prompt_text.json` alongside the SFT checkpoint directory.

```bash
set -e
rl="$PWD/docs/rl (future direction)"
out="$rl/run-strategyqa"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
results="$(mktemp -d "$out/recheck-XXXXXX")"

evaluate_checkpoint() {
    python "$rl/paper_sft.py" eval \
        --base_model_name_or_path Qwen/Qwen2.5-7B-Instruct \
        --model_name_or_path "$1" --output_dir "$2" \
        --dataset stratgeqa_agent --add_soft_prompts True \
        --parameter_efficient_mode lora+prompt-tuning \
        --extract_step_type_tokens memory --load_in_8bit True \
        --decoding_scheme greedy --batch_size 64 --max_length 850 \
        --num_test 1200 --seed 300
}
evaluate_checkpoint "$out/sft/checkpoint-100" "$results/sft"
evaluate_checkpoint "$out/grpo" "$results/grpo"
echo "$results"
```

Each run prints `Accuracy` and `num test`. The evaluator saves the decoded text and correctness label for each question under the corresponding results directory in `stratgeqa_agent/Qwen/Qwen2.5-7B-Instruct_output.json`.
