# StrategyQA with SFT and GRPO

We trained Qwen2.5-7B-Instruct with LoRA and soft prompts. Starting from SFT step 100 (about one epoch), one epoch of GRPO improved final answer accuracy by **20.70 percentage points**. The best SFT checkpoint from a separate, longer run scored **78.72%**, 17 more correct answers than GRPO.

| Model | Correct | Accuracy | Missing answers | [CSV column](predictions.csv) |
| --- | ---: | ---: | ---: | --- |
| SFT, step 100 | 381/686 | 55.54% | 146 | `sft` |
| SFT step 100 + GRPO, frozen step embeddings | 523/686 | 76.24% | 2 | `grpo` |
| Best observed SFT, step 534 (5.33 epochs) | 540/686 | 78.72% | 0 | `sft_534` |

We selected step 534 by comparing test accuracy at steps 267, 534 and 801. This score is a retrospective reference. GRPO started from step 100 while the learning rate was still warming up. The gain includes improved answer formatting and does not establish better reasoning.

## Run the experiments

Use the [Qwen environment](../qwen/README.md) with bitsandbytes 0.48.2 and one GPU. Run from the repository root. Training creates a fresh run directory. You can rerun evaluation independently on saved checkpoints.

```bash
rl="docs/rl (future direction)"

# SFT to step 100, then GRPO
bash "$rl/train.sh"
bash "$rl/eval.sh"

# Longer SFT baseline, stopping at step 534
bash "$rl/train.sh" --sft-534 "$rl/run-sft-534"
bash "$rl/eval.sh" --sft-534 "$rl/run-sft-534"
```

[train.sh](train.sh) calls [train.py](../../train.py) and, for the first experiment, [grpo.py](grpo.py). GRPO samples four completions of up to 512 new tokens for each of 1,603 questions and takes 51 optimizer steps. A correct final answer earns 1 point. The [process reward](process_reward.py) adds up to 0.25 for ordered word and bigram overlap with reference steps of the same type.

Both `train.sh` and `grpo.py` accept `--freeze-step-embeddings` (default) or `--train-step-embeddings`. The latter updates the input and output rows for four memory and four reason tokens alongside LoRA. Other prompt rows and the output bias remain frozen.

```bash
bash "$rl/train.sh" --train-step-embeddings "$rl/run-step"
bash "$rl/eval.sh" "$rl/run-step"
```

## Evaluation

[eval.sh](eval.sh) calls [eval.py](../../eval.py) with the INT8 backbone, LoRA adapter and saved soft prompts. Each input contains the question and learned prefix tokens. The model generates one greedy completion with a batch size of 64 and a limit of 850 tokens including the padded prompt. Each run saves decoded text and correctness labels in a fresh `eval-XXXXXX/` directory.

The [data loader](../../load_data/preprocess.py) skips index 49 of the [cleaned test file](../../load_data/dataset_folder/StrategyQA_test_clean.json) because it has no reference steps. All three evaluations use the remaining 686 questions in file order. Zero-based index 532 also appears in training.

The scorer takes the first occurrence of `The answer is: ` followed by a number, `True` or `False`. Matching ignores case, then the extracted value must equal the gold answer exactly. Missing answers count as incorrect. Intermediate steps receive no evaluation score. To verify accuracy, count exact matches against `gold` in [predictions.csv](predictions.csv) and divide by 686, including blank predictions in the denominator.
