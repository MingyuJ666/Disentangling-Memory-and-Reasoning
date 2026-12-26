# Future Direction: Reinforcement Learning for Memory and Reasoning

One direction for future work is to use reinforcement learning to teach a model when to recall facts and when to draw inferences. After supervised fine-tuning, we could use Group Relative Policy Optimization (GRPO) to compare multiple responses to the same question. Beyond final answer accuracy, we could reward factual support for memory steps and logical consistency in reasoning steps.

An open question is whether this feedback improves the model’s ability to distinguish recall from reasoning. We could test this by comparing against an answer-only reward and evaluating both step quality and final answer accuracy on held-out questions.

## StrategyQA after one epoch of SFT

We trained Qwen2.5-7B-Instruct with LoRA and soft prompts for approximately one epoch (100 optimizer steps), then continued from that checkpoint for one epoch of GRPO. Both evaluations used the same questions, greedy decoding, a batch size of 64 and a limit of 850 tokens including the padded input.

| Training | Correct | Accuracy | Change from SFT |
| --- | ---: | ---: | ---: |
| One epoch of SFT | 381/686 | 55.54% | — |
| Same SFT checkpoint + GRPO | 523/686 | 76.24% | +20.70 pp |

GRPO improved final answer accuracy by 142 net correct answers in this run. The SFT checkpoint was still in learning rate warmup. This comparison does not isolate the contribution of the process reward or measure reasoning quality.

The [paired predictions](predictions.csv) use zero-based indices from the cleaned test file. The repository evaluator skips index 49 because it has no reference steps. Index 532 also occurs in training and both models answered it correctly. Empty predictions indicate a missing answer.

### Training and evaluation

GRPO samples four completions per question with a limit of 512 new tokens. Each completion earns 1 for a correct final answer plus up to 0.25 for matching the reference steps. The [process score](process_reward.py) matches memory and reasoning steps in order using word and bigram overlap within each step type. Only the LoRA weights are updated. The run used 1,603 training questions and 51 updates.

From the repository root, use the [Qwen environment](../qwen/README.md) with bitsandbytes 0.48.2 and a single GPU.

```bash
bash "docs/rl (future direction)/run_strategyqa.sh"
```

The script creates a fresh `run-strategyqa/` directory beside the script and stops if it already exists. It saves the SFT checkpoint at step 100 and runs both evaluations through [the repository evaluator](../../eval.py). To run an answer-only control in a separate directory, set `--process-weight` to 0 and change the output directory in the script.
