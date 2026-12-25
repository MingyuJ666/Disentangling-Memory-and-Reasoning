# Future Direction: Reinforcement Learning for Memory and Reasoning

One direction for future work is to use reinforcement learning to teach a model when to recall facts and when to draw inferences. After supervised fine-tuning, we could use Group Relative Policy Optimization (GRPO) to compare multiple responses to the same question. Beyond final answer accuracy, we could reward factual support for memory steps and logical consistency in reasoning steps.

An open question is whether this feedback improves the model’s ability to distinguish recall from reasoning. We could test this by comparing against an answer-only reward and evaluating both step quality and final answer accuracy on held-out questions.

## Answer-only GRPO on StrategyQA

One epoch over 1,603 training questions produced 6,412 completions and 51 LoRA updates. Of the 1,603 groups, 915 contained both correct and incorrect answers. The starting SFT checkpoint was at step 96.

| Greedy decoding budget | SFT correct | GRPO correct | Change | Missing answers (SFT / GRPO) |
| --- | ---: | ---: | ---: | ---: |
| 850 total tokens | 473/687 (68.85%) | 504/687 (73.36%) | +4.51 pp | 3 / 1 |
| 256 new tokens | 221/687 (32.17%) | 503/687 (73.22%) | +41.05 pp | 389 / 3 |

The 850-token comparison gives both models room to finish. At 256 new tokens the SFT model frequently failed to produce a parseable answer. Among the 298 questions with parseable answers from both models at that budget, SFT answered 221 correctly and GRPO answered 234 correctly. These results measure final answers only.

One test question (index 532) also appears in training. Excluding it gives 473/686 (68.95%) for SFT and 504/686 (73.47%) for GRPO at 850 total tokens. See [per-question predictions](predictions.csv) in zero-based test file order. Empty cells indicate missing answers.

### Reproduce the run

Use the [Qwen environment](../qwen/README.md) with one GPU. Start from the repository root with the Qwen2.5-7B-Instruct SFT adapter, tokenizer and soft prompts in `qwen-runs/main`. The script reads the cleaned StrategyQA splits from `load_data/dataset_folder`.

```bash
export PYTHONPATH=. CUDA_VISIBLE_DEVICES=0
rl="docs/rl (future direction)"
python -B "$rl/grpo.py"
python -B "$rl/grpo.py" --evaluate qwen-runs/main --max-length 850
python -B "$rl/grpo.py" --evaluate "$rl/run-YYYYMMDD-HHMMSS" --max-length 850
```

Use the directory printed by training in the last command. Add `--groups 4` to limit a command to four questions.

Training shuffles the data once (seed 42). For each question, Qwen samples four completions of up to 256 tokens at temperature 1. A completion earns 1 if it ends with the correct `The answer is: True` or `The answer is: False`, and 0 otherwise. There is no process reward. Rewards are standardized within each group. Groups with identical rewards contribute zero gradient.

Each batch of up to 32 questions gets one on-policy LoRA update if any group has mixed rewards. The optimizer is AdamW with learning rate 1e-5, no weight decay and gradient norm capped at 1. Soft prompts stay frozen. There is no KL penalty.

Evaluation uses greedy decoding in batches of 128. The 850-token limit includes the left-padded prompt. Omit `--max-length 850` for the 256-new-token comparison. It scores the first explicit True/False answer after `The answer is:`, ignoring case. Missing answers count as incorrect.
