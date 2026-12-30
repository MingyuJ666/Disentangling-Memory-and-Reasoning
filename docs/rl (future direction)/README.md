# StrategyQA with SFT and GRPO

Qwen2.5-7B-Instruct reached **80.03% (549/686)** after two epochs of GRPO starting from SFT checkpoint 534. All GRPO runs used **a final answer reward plus a process reward** (weight 0.25). We updated only LoRA weights and **froze the input embeddings and output projection rows for all `memory` and `reason` tokens**.

This is **GRPO with reference-based CoT supervision**, where the model is still encouraged to follow the reference CoT, much like in SFT.

```math
R = \underbrace{\mathbb{1}[\hat{y}=y^{\ast}]}_{\text{Answer Reward}} + 0.25 \cdot \underbrace{\text{Overlap}(\widehat{\text{CoT}}, \text{CoT}^{\ast})}_{\text{Process Reward}}
```

| Model | Correct | Accuracy | Missing answers | [CSV column](predictions.csv) |
| --- | ---: | ---: | ---: | --- |
| SFT, step 100 | 381/686 | 55.54% | 146 | `sft` |
| SFT step 100 + GRPO | 523/686 | 76.24% | 2 | `grpo` |
| Best observed SFT, step 534 (5.33 epochs) | 540/686 | 78.72% | 0 | `sft_534` |
| SFT step 534 + GRPO epoch 1 | 542/686 | 79.01% | 0 | `grpo_534` |
| **SFT step 534 + GRPO epoch 2** | **549/686** | **80.03%** | 0 | `grpo_534_epoch2` |

Epoch 2 corrected 45 errors from epoch 1 and introduced 38, a net gain of 7 answers (+1.02 percentage points). Across both epochs, accuracy rose 1.31 percentage points from SFT step 534. We selected step 534 by comparing test accuracy at steps 267, 534 and 801. This single run leaves the size and consistency of the gain uncertain.

At step 100, SFT was still in learning rate warmup. The 20.70 percentage point gain includes a drop in missing answers from 146 to 2.

## Checkpoints

You can find the [SFT and GRPO checkpoints here](checkpoints/).

| Qwen2.5-7B-Instruct adapter | Git LFS file | Direct download |
| --- | --- | --- |
| SFT step 534 | [SFT ZIP](checkpoints/strategyqa-sft-534.zip) | [Download SFT](https://github.com/MingyuJ666/Disentangling-Memory-and-Reasoning/releases/download/strategyqa-534-v1/strategyqa-sft-534.zip) |
| SFT step 534 + GRPO epoch 1 | [GRPO ZIP](checkpoints/strategyqa-grpo-534-epoch1.zip) | [Download GRPO](https://github.com/MingyuJ666/Disentangling-Memory-and-Reasoning/releases/download/strategyqa-534-v1/strategyqa-grpo-534-epoch1.zip) |
| SFT step 534 + GRPO epoch 2 | [GRPO ZIP](checkpoints/strategyqa-grpo-534-epoch2.zip) | [Download GRPO](https://github.com/MingyuJ666/Disentangling-Memory-and-Reasoning/releases/download/strategyqa-534-v1/strategyqa-grpo-534-epoch2.zip) |

Each ZIP contains the LoRA adapter, soft prompt embeddings, prompt definitions and tokenizer. Extract the archive and use the inner directory with the Qwen2.5-7B-Instruct base model and this project's soft prompt loader. Optimizer states are excluded. To verify all three downloads, save [SHA256SUMS](checkpoints/SHA256SUMS) beside them and run `sha256sum -c SHA256SUMS`.

## Training Tutorial

An **epoch** is one full pass through the training data. A **step** is one optimizer update. The number of steps per epoch depends on the dataset size and effective batch size.

In [train.sh](train.sh), set `sft_epochs` to control SFT through `--num_train_epochs`, or replace `--num_train_epochs "$sft_epochs"` with `--max_steps N` to specify the number of updates. Set `grpo_epochs` to control GRPO separately. We recommend choosing the SFT checkpoint with the highest validation accuracy as the starting point for GRPO. The best step can vary across training configurations. The script starts GRPO from the final SFT weights, so set the SFT training length to match your selected checkpoint. The script defaults to one SFT epoch and two GRPO epochs. For the reported runs, we used a process reward weight of 0.25 and frozen `memory` and `reason` embeddings. Starting from step 534 in our longer SFT run, accuracy increased from 78.72% to 79.01% after one epoch and **80.03%** after two.

### Run the scripts

Use the [Qwen environment](../qwen/README.md) with bitsandbytes 0.48.2 and one GPU. Run from the repository root. Training creates a fresh run directory. You can rerun evaluation independently on saved checkpoints.

```bash
rl="docs/rl (future direction)"

# Run SFT followed by GRPO
bash "$rl/train.sh"
bash "$rl/eval.sh"
```

[train.sh](train.sh) calls [train.py](../../train.py) then [grpo.py](grpo.py). GRPO samples four completions of up to 512 new tokens for each of 1,603 questions and takes up to 51 optimizer steps per epoch. A correct final answer earns 1 point. The [process reward](process_reward.py) adds up to 0.25 for ordered word and bigram overlap with reference steps of the same type.

Both `train.sh` and `grpo.py` accept `--freeze-step-embeddings` (default) or `--train-step-embeddings`. The latter updates the input and output rows for four memory and four reason tokens alongside LoRA. Other prompt rows and the output bias remain frozen.

```bash
bash "$rl/train.sh" --train-step-embeddings "$rl/run-step"
bash "$rl/eval.sh" "$rl/run-step"
```

## Evaluation

[eval.sh](eval.sh) calls [eval.py](../../eval.py) with the INT8 backbone, LoRA adapter and saved soft prompts. Each input contains the question and learned prefix tokens. The model generates one greedy completion with a batch size of 64 and a limit of 850 tokens including the padded prompt. Each run saves decoded text and correctness labels in a fresh `eval-XXXXXX/` directory.

The [data loader](../../load_data/preprocess.py) skips index 49 of the [cleaned test file](../../load_data/dataset_folder/StrategyQA_test_clean.json) because it has no reference steps. All four evaluations use the remaining 686 questions in file order. Zero-based index 532 also appears in training.

The scorer takes the first occurrence of `The answer is: ` followed by a number, `True` or `False`. Matching ignores case, then the extracted value must equal the gold answer exactly. Missing answers count as incorrect. Intermediate steps receive no evaluation score. To verify accuracy, count exact matches against `gold` in [predictions.csv](predictions.csv) and divide by 686, including blank predictions in the denominator.

We’re excited to share what we’ve learned from our RL experiments in a new blog post coming soon!
